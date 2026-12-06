import pickle
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torchvision.models import resnet18, ResNet18_Weights

SCORE_FILE = Path("data/imagenet-data-score.pt")
FEATURE_DIR = Path("data/imagenet_resnet18_features_chunks")

TOTAL = 1281167
CHUNK_SIZE = 50000

# 均勻抽 10 個 class 做驗證
CHECK_CLASSES = [0, 111, 222, 333, 444, 555, 666, 777, 888, 999]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

# --------------------------------------------------
# Load EL2N score
# --------------------------------------------------
print("\nLoading EL2N score...")

with open(SCORE_FILE, "rb") as f:
    score = pickle.load(f)

targets = score["targets"].long()
el2n = score["el2n"].float()

assert len(targets) == TOTAL
assert len(el2n) == TOTAL

# --------------------------------------------------
# Function: load stored feature by global image index
# --------------------------------------------------
def load_features(indices):
    indices = list(map(int, indices))

    result = torch.empty(
        (len(indices), 512),
        dtype=torch.float32
    )

    # group indices by chunk
    groups = {}

    for out_pos, idx in enumerate(indices):
        start = (idx // CHUNK_SIZE) * CHUNK_SIZE
        groups.setdefault(start, []).append((out_pos, idx))

    for start, items in groups.items():

        end = min(start + CHUNK_SIZE, TOTAL)

        file = FEATURE_DIR / (
            f"features_{start:07d}_{end-1:07d}.pt"
        )

        if not file.exists():
            raise FileNotFoundError(file)

        data = torch.load(
            file,
            map_location="cpu",
            weights_only=False
        )

        feat = data["features"].float()

        for out_pos, idx in items:
            result[out_pos] = feat[idx - start]

        del data, feat

    return F.normalize(result, p=2, dim=1)

# --------------------------------------------------
# HF author IPC100
# --------------------------------------------------
print("Loading author's EL2N IPC100 dataset...")

hf = load_dataset(
    "he-yang/2025-rethinkdc-imagenet-el2n-ipc-100",
    split="train"
)

print("HF images:", len(hf))

hf_labels = list(map(int, hf["class_id"]))

# --------------------------------------------------
# Same ResNet18 representation
# --------------------------------------------------
weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()

model = resnet18(weights=weights)
model.fc = nn.Identity()
model = model.to(device)
model.eval()

def encode_hf(row_ids, batch_size=32):

    all_features = []

    with torch.inference_mode():

        for s in range(0, len(row_ids), batch_size):

            ids = row_ids[s:s+batch_size]

            images = []

            for i in ids:
                img = hf[i]["image"].convert("RGB")
                images.append(transform(img))

            images = torch.stack(images).to(device)

            feat = model(images)
            feat = F.normalize(feat, p=2, dim=1)

            all_features.append(feat.cpu())

    return torch.cat(all_features, dim=0)

# --------------------------------------------------
# Verification
# --------------------------------------------------

total_checked = 0
total_inside = 0
all_similarity = []

print("\n==============================================")
print("EL2N IMAGE-LEVEL MAPPING VERIFICATION")
print("==============================================")

for c in CHECK_CLASSES:

    print(f"\nClass {c}")

    # Full local ImageNet indices of this class
    class_indices = torch.nonzero(
        targets == c,
        as_tuple=False
    ).flatten()

    # Lowest EL2N 100 according to our mapping
    class_el2n = el2n[class_indices]

    order = torch.argsort(class_el2n)

    reconstructed_top100 = set(
        class_indices[order[:100]].tolist()
    )

    # Load ALL local features in this class
    local_indices = class_indices.tolist()
    local_features = load_features(local_indices)

    # All 100 author IPC100 images for this class
    hf_rows = [
        i for i, y in enumerate(hf_labels)
        if y == c
    ]

    print(
        " Local full images:",
        len(local_indices),
        "| HF IPC100 images:",
        len(hf_rows)
    )

    if len(hf_rows) != 100:
        print(" WARNING: HF class does not contain exactly 100 images")

    hf_features = encode_hf(hf_rows)

    # cosine similarity:
    # [100,512] @ [512,N]
    similarity = hf_features @ local_features.T

    best_sim, best_pos = similarity.max(dim=1)

    matched_global_indices = [
        local_indices[p]
        for p in best_pos.tolist()
    ]

    inside = sum(
        idx in reconstructed_top100
        for idx in matched_global_indices
    )

    unique_matches = len(set(matched_global_indices))

    total_checked += len(hf_rows)
    total_inside += inside
    all_similarity.extend(best_sim.tolist())

    print(
        f" Matched to reconstructed EL2N Top100:"
        f" {inside}/{len(hf_rows)}"
    )

    print(
        f" Unique nearest images:"
        f" {unique_matches}/{len(hf_rows)}"
    )

    print(
        f" Cosine similarity:"
        f" mean={best_sim.mean().item():.6f},"
        f" min={best_sim.min().item():.6f},"
        f" max={best_sim.max().item():.6f}"
    )

    print(" First 5 matches:")

    for j in range(min(5, len(hf_rows))):
        idx = matched_global_indices[j]

        print(
            f"   HF row {hf_rows[j]}"
            f" -> ImageNet index {idx}"
            f" | sim={best_sim[j].item():.6f}"
            f" | EL2N={el2n[idx].item():.6f}"
            f" | in Top100={idx in reconstructed_top100}"
        )

# --------------------------------------------------
# Overall
# --------------------------------------------------

sims = torch.tensor(all_similarity)

print("\n==============================================")
print("OVERALL RESULT")
print("==============================================")

print("Checked HF images :", total_checked)

print(
    "Matched into reconstructed Top100 :",
    f"{total_inside}/{total_checked}",
    f"({100*total_inside/total_checked:.2f}%)"
)

print(
    "Mean cosine similarity :",
    f"{sims.mean().item():.6f}"
)

print(
    "Median cosine similarity:",
    f"{sims.median().item():.6f}"
)

print(
    "Minimum cosine similarity:",
    f"{sims.min().item():.6f}"
)

print("\nDone.")
