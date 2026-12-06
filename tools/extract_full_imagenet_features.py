import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18, ResNet18_Weights
from PIL import ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

# =========================
# Settings
# =========================
TRAIN_DIR = Path(
    os.environ.get("IMAGENET_TRAIN_DIR", "data/imagenet/train")
)

OUT_DIR = Path(
    "data/imagenet_resnet18_features_chunks"
)

BATCH_SIZE = 64
NUM_WORKERS = 4
CHUNK_SIZE = 50000

OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# Device
# =========================
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

device = torch.device("cuda")

print("Device:", device)
print("GPU:", torch.cuda.get_device_name(0))

# =========================
# Pretrained ResNet-18
# =========================
weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()

dataset = ImageFolder(
    TRAIN_DIR,
    transform=transform,
)

print("Images :", len(dataset))
print("Classes:", len(dataset.classes))

if len(dataset) != 1281167:
    raise RuntimeError(
        f"Unexpected ImageNet size: {len(dataset)}"
    )

model = resnet18(weights=weights)
model.fc = nn.Identity()
model = model.to(device)
model.eval()

# =========================
# Feature extraction
# =========================
total = len(dataset)

pbar = tqdm(
    total=total,
    desc="Full ImageNet Feature Extraction",
    unit="img",
    dynamic_ncols=True,
)

for start in range(0, total, CHUNK_SIZE):

    end = min(start + CHUNK_SIZE, total)

    out_file = OUT_DIR / (
        f"features_{start:07d}_{end-1:07d}.pt"
    )

    # Already completed -> skip
    if out_file.exists():
        print(f"\n[SKIP] {out_file}")
        pbar.update(end - start)
        continue

    print(
        f"\n[PROCESS] index {start:,} -> {end-1:,}"
    )

    subset = Subset(
        dataset,
        range(start, end)
    )

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    chunk_features = []

    with torch.inference_mode():

        for images, _ in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            features = model(images)

            # Same idea as previous experiment:
            # 512-D + L2 normalization
            features = F.normalize(
                features,
                p=2,
                dim=1
            )

            # Save CPU float16 to reduce storage
            chunk_features.append(
                features.cpu().half()
            )

            pbar.update(images.size(0))

    chunk_features = torch.cat(
        chunk_features,
        dim=0
    )

    assert chunk_features.shape == (
        end - start,
        512
    )

    data = {
        "start_index": start,
        "end_index": end,
        "features": chunk_features,
    }

    # Atomic save:
    # interrupted save will not destroy completed file
    tmp_file = Path(str(out_file) + ".tmp")

    if tmp_file.exists():
        tmp_file.unlink()

    torch.save(
        data,
        tmp_file
    )

    os.replace(
        tmp_file,
        out_file
    )

    print(
        f"[SAVED] {out_file} "
        f"{tuple(chunk_features.shape)}"
    )

pbar.close()

print("\n=================================")
print("Feature extraction completed.")
print("Output:", OUT_DIR)
print("=================================")
