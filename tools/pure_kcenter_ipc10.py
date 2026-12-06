import os
import csv
import shutil
import time
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.datasets import ImageFolder
from tqdm import tqdm


# ============================================================
# Settings
# ============================================================

TRAIN_DIR = Path(
    os.environ.get("IMAGENET_TRAIN_DIR", "data/imagenet/train")
)

FEATURE_DIR = Path(
    "data/imagenet_resnet18_features_chunks"
)

OUT_DIR = Path(
    "data/pure_kcenter_ipc10"
)

TRAIN_OUT_DIR = Path(
    "data/pure_kcenter_ipc10_hard"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

TOTAL = 1281167
NUM_CLASSES = 1000
FEATURE_DIM = 512
CHUNK_SIZE = 50000

# Pure K-Center:
# directly select 10 representative images per class
KCENTER_K = 10

KMEANS_ITERS = 30
SEED = 1234

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("============================================")
print("Pure K-Center IPC10")
print("============================================")
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# Load ImageNet indexing
# ============================================================

print("\nScanning ImageNet train directory...")

dataset = ImageFolder(
    str(TRAIN_DIR)
)

targets = torch.tensor(
    dataset.targets,
    dtype=torch.long
)

assert len(dataset) == TOTAL
assert len(targets) == TOTAL
assert len(dataset.classes) == NUM_CLASSES

counts = torch.bincount(
    targets,
    minlength=NUM_CLASSES
)

starts = torch.zeros(
    NUM_CLASSES,
    dtype=torch.long
)

starts[1:] = torch.cumsum(
    counts,
    dim=0
)[:-1]

ends = starts + counts

# ImageFolder ordering should be class-contiguous
for c in range(NUM_CLASSES):

    s = int(starts[c])
    e = int(ends[c])

    if not torch.all(
        targets[s:e] == c
    ):
        raise RuntimeError(
            f"Class {c} is not contiguous."
        )

print("ImageNet loaded.")
print("Total images:", len(dataset))
print("Classes:", len(dataset.classes))
print(
    "Class counts:",
    "min =", int(counts.min()),
    "max =", int(counts.max()),
    "mean =", float(counts.float().mean())
)


# ============================================================
# Feature chunk cache
# ============================================================

chunk_cache = OrderedDict()

# Neighboring classes usually share the same chunk
MAX_CACHE = 2


def load_chunk(chunk_start):

    chunk_end = min(
        chunk_start + CHUNK_SIZE,
        TOTAL
    )

    if chunk_start in chunk_cache:

        tensor = chunk_cache.pop(
            chunk_start
        )

        chunk_cache[
            chunk_start
        ] = tensor

        return tensor

    file = FEATURE_DIR / (
        f"features_{chunk_start:07d}_"
        f"{chunk_end - 1:07d}.pt"
    )

    if not file.exists():
        raise FileNotFoundError(
            f"Missing feature chunk: {file}"
        )

    data = torch.load(
        file,
        map_location="cpu",
        weights_only=False
    )

    tensor = data["features"]

    expected = (
        chunk_end - chunk_start
    )

    if tensor.shape != (
        expected,
        FEATURE_DIM
    ):
        raise RuntimeError(
            f"Bad feature shape in {file}: "
            f"{tensor.shape}"
        )

    chunk_cache[
        chunk_start
    ] = tensor

    while len(chunk_cache) > MAX_CACHE:
        chunk_cache.popitem(
            last=False
        )

    return tensor


def load_feature_range(start, end):

    pieces = []

    pos = start

    while pos < end:

        chunk_start = (
            pos // CHUNK_SIZE
        ) * CHUNK_SIZE

        chunk_end = min(
            chunk_start + CHUNK_SIZE,
            TOTAL
        )

        tensor = load_chunk(
            chunk_start
        )

        local_start = (
            pos - chunk_start
        )

        actual_end = min(
            end,
            chunk_end
        )

        local_end = (
            actual_end - chunk_start
        )

        pieces.append(
            tensor[
                local_start:local_end
            ]
        )

        pos = actual_end

    x = torch.cat(
        pieces,
        dim=0
    ).float()

    # Same feature geometry used by previous experiments
    x = F.normalize(
        x,
        p=2,
        dim=1
    )

    return x


# ============================================================
# K-Center Greedy
# ============================================================

def kcenter_select(features, k):

    """
    features:
        [N, 512], L2 normalized

    Returns:
        selected local indices
        coverage radius
    """

    # First point: nearest sample to class feature mean
    mean_feature = features.mean(dim=0)

    mean_feature = F.normalize(
        mean_feature.unsqueeze(0),
        dim=1
    ).squeeze(0)

    similarities = features @ mean_feature

    first = torch.argmax(
        similarities
    ).item()

    selected = [first]

    # cosine distance
    min_dist = 1.0 - (
        features @ features[first]
    )

    # Farthest-first greedy
    for _ in range(1, k):

        next_idx = torch.argmax(
            min_dist
        ).item()

        selected.append(
            next_idx
        )

        new_dist = 1.0 - (
            features @ features[next_idx]
        )

        min_dist = torch.minimum(
            min_dist,
            new_dist
        )

    coverage_radius = (
        min_dist.max().item()
    )

    return selected, coverage_radius


# ============================================================
# Run class-wise Pure K-Center
# ============================================================

manifest_rows = []
stat_rows = []

all_inertia = []
all_radius = []

start_time = time.time()

print("\nRunning class-wise K-Center K=10...")

for c in tqdm(
    range(NUM_CLASSES),
    desc="Classes"
):

    s = int(
        starts[c]
    )

    e = int(
        ends[c]
    )

    x = load_feature_range(
        s,
        e
    ).to(device)

    reps, radius = kcenter_select(
        features=x,
        k=KCENTER_K
    )

    # Only kept so the original CSV/summary code can run.
    # K-Center itself does not use K-Means inertia.
    inertia = 0.0

    if len(reps) != KCENTER_K:
        raise RuntimeError(
            f"Class {c}: "
            f"selected {len(reps)}, "
            f"expected {KCENTER_K}"
        )

    all_inertia.append(
        inertia
    )

    all_radius.append(
        radius
    )

    wnid = dataset.classes[c]

    for cluster_id, local_idx in enumerate(
        reps
    ):

        global_idx = (
            s + local_idx
        )

        image_path, label = (
            dataset.samples[
                global_idx
            ]
        )

        if label != c:
            raise RuntimeError(
                f"Label mismatch at "
                f"global index {global_idx}"
            )

        manifest_rows.append({
            "global_index": global_idx,
            "class_id": c,
            "wnid": wnid,
            "cluster_id": cluster_id,
            "source_path": image_path,
        })

    stat_rows.append({
        "class_id": c,
        "wnid": wnid,
        "num_images": e - s,
        "selected": KCENTER_K,
        "kmeans_inertia": inertia,
        "coverage_radius": radius,
    })


elapsed = time.time() - start_time

if len(
    manifest_rows
) != NUM_CLASSES * KCENTER_K:

    raise RuntimeError(
        f"Selected {len(manifest_rows)} images, "
        f"expected {NUM_CLASSES * KCENTER_K}"
    )


# ============================================================
# Save manifests
# ============================================================

manifest_file = (
    OUT_DIR /
    "kcenter_ipc10_manifest.csv"
)

with open(
    manifest_file,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "global_index",
            "class_id",
            "wnid",
            "cluster_id",
            "source_path",
        ]
    )

    writer.writeheader()
    writer.writerows(
        manifest_rows
    )


stats_file = (
    OUT_DIR /
    "class_statistics.csv"
)

with open(
    stats_file,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "class_id",
            "wnid",
            "num_images",
            "selected",
            "kmeans_inertia",
            "coverage_radius",
        ]
    )

    writer.writeheader()
    writer.writerows(
        stat_rows
    )


mean_inertia = sum(
    all_inertia
) / len(all_inertia)

mean_radius = sum(
    all_radius
) / len(all_radius)


summary_file = (
    OUT_DIR /
    "summary.txt"
)

summary_text = (
    "Pure K-Center IPC10\n"
    "====================\n"
    f"Total ImageNet images: {TOTAL}\n"
    f"Classes: {NUM_CLASSES}\n"
    f"Selected per class: {KCENTER_K}\n"
    f"Final images: {len(manifest_rows)}\n"
    f"Feature dimension: {FEATURE_DIM}\n"
    f"K-Means iterations: {KMEANS_ITERS}\n"
    f"Mean K-Means inertia: {mean_inertia:.6f}\n"
    f"Mean coverage radius: {mean_radius:.6f}\n"
    f"Selection time: {elapsed / 60:.2f} min\n"
)

summary_file.write_text(
    summary_text,
    encoding="utf-8"
)

print("\n============================================")
print("Selection completed")
print("============================================")
print(summary_text)

print(
    "Manifest:",
    manifest_file
)


# ============================================================
# Build 224x224 hard-label training dataset
# ============================================================

print("\nBuilding 224x224 training dataset...")

if TRAIN_OUT_DIR.exists():

    print(
        "Removing existing:",
        TRAIN_OUT_DIR
    )

    shutil.rmtree(
        TRAIN_OUT_DIR
    )

TRAIN_OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for row in tqdm(
    manifest_rows,
    desc="Saving images"
):

    class_id = int(
        row["class_id"]
    )

    global_idx = int(
        row["global_index"]
    )

    src = Path(
        row["source_path"]
    )

    class_dir = (
        TRAIN_OUT_DIR /
        f"{class_id:04d}"
    )

    class_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with Image.open(
        src
    ) as img:

        img = img.convert(
            "RGB"
        )

        img = img.resize(
            (224, 224),
            resample=Image.Resampling.BILINEAR
        )

        out_name = (
            f"{global_idx:07d}_"
            f"{src.stem}.png"
        )

        img.save(
            class_dir / out_name,
            format="PNG"
        )


# ============================================================
# Final verification
# ============================================================

print("\nVerifying generated dataset...")

check_dataset = ImageFolder(
    str(TRAIN_OUT_DIR)
)

check_targets = torch.tensor(
    check_dataset.targets
)

check_counts = torch.bincount(
    check_targets,
    minlength=NUM_CLASSES
)

print(
    "Total generated images:",
    len(check_dataset)
)

print(
    "Classes:",
    len(check_dataset.classes)
)

print(
    "Min IPC:",
    int(check_counts.min())
)

print(
    "Max IPC:",
    int(check_counts.max())
)

assert len(
    check_dataset
) == 10000

assert len(
    check_dataset.classes
) == 1000

assert int(
    check_counts.min()
) == 10

assert int(
    check_counts.max()
) == 10

print("\nPASS: Pure K-Center IPC10 dataset is ready.")
print(
    "Training directory:",
    TRAIN_OUT_DIR
)
