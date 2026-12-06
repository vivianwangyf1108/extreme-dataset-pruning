import os
import csv
import pickle
import time
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.datasets import ImageFolder
from tqdm import tqdm

# ============================================================
# Settings
# ============================================================

TRAIN_DIR = Path(
    os.environ.get("IMAGENET_TRAIN_DIR", "data/imagenet/train")
)

SCORE_FILE = Path(
    "data/imagenet-data-score.pt"
)

FEATURE_DIR = Path(
    "data/imagenet_resnet18_features_chunks"
)

OUT_DIR = Path(
    "data/kmeans100_el2n_ipc10"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

TOTAL = 1281167
NUM_CLASSES = 1000
FEATURE_DIM = 512
CHUNK_SIZE = 50000

# Stage 1
KMEANS_K = 100

# Stage 2
FINAL_K = 10

# K-Means settings
KMEANS_ITERS = 30
SEED = 1234

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("============================================")
print("K-Means100 -> EL2N10")
print("============================================")
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# Load EL2N scores
# ============================================================

print("\nLoading EL2N scores...")

with open(SCORE_FILE, "rb") as f:
    score = pickle.load(f)

targets = score["targets"].long()
el2n = score["el2n"].float()

assert len(targets) == TOTAL
assert len(el2n) == TOTAL

# ImageFolder order has already been verified against score mapping.
# ImageNet classes must be contiguous in ImageFolder ordering.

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

# Extra sanity check
for c in range(NUM_CLASSES):
    s = int(starts[c])
    e = int(ends[c])

    if not torch.all(targets[s:e] == c):
        raise RuntimeError(
            f"Class {c} is not contiguous in score ordering."
        )

print("EL2N mapping loaded.")
print("Class counts:")
print(
    " min =", int(counts.min()),
    "max =", int(counts.max()),
    "mean =", float(counts.float().mean())
)

# ============================================================
# Feature chunk cache
# ============================================================

# Keep 2 chunks in RAM.
# Because ImageNet is class-sorted, neighboring classes usually
# reuse the same 50k feature chunk.
chunk_cache = OrderedDict()
MAX_CACHE = 2


def load_chunk(chunk_start):

    chunk_end = min(
        chunk_start + CHUNK_SIZE,
        TOTAL
    )

    if chunk_start in chunk_cache:
        tensor = chunk_cache.pop(chunk_start)
        chunk_cache[chunk_start] = tensor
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

    expected = chunk_end - chunk_start

    if tensor.shape != (expected, FEATURE_DIM):
        raise RuntimeError(
            f"Bad feature shape in {file}: "
            f"{tensor.shape}"
        )

    chunk_cache[chunk_start] = tensor

    while len(chunk_cache) > MAX_CACHE:
        chunk_cache.popitem(last=False)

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

        local_start = pos - chunk_start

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

    # Features were already normalized during extraction,
    # normalize again only for numerical safety.
    x = F.normalize(
        x,
        p=2,
        dim=1
    )

    return x


# ============================================================
# Torch K-Means
# ============================================================

def run_kmeans(x, k, seed, max_iter=30):

    """
    x: [N, D], CUDA float32

    Returns:
        representative_positions:
            local positions in x, length k

        inertia:
            mean squared distance to assigned centroid

        radius:
            maximum Euclidean distance to assigned centroid
    """

    n, d = x.shape

    if n < k:
        raise ValueError(
            f"N={n} < K={k}"
        )

    # Deterministic initialization
    g = torch.Generator(
        device="cpu"
    )
    g.manual_seed(seed)

    perm = torch.randperm(
        n,
        generator=g
    )[:k]

    centroids = x[
        perm.to(x.device)
    ].clone()

    previous_labels = None

    for iteration in range(max_iter):

        # Squared Euclidean distance
        # x and centroid are L2-normalized.
        dist = torch.cdist(
            x,
            centroids,
            p=2
        ) ** 2

        labels = torch.argmin(
            dist,
            dim=1
        )

        # Early stop
        if (
            previous_labels is not None
            and torch.equal(
                labels,
                previous_labels
            )
        ):
            break

        previous_labels = labels.clone()

        new_centroids = torch.zeros_like(
            centroids
        )

        cluster_counts = torch.bincount(
            labels,
            minlength=k
        )

        new_centroids.index_add_(
            0,
            labels,
            x
        )

        nonempty = cluster_counts > 0

        new_centroids[nonempty] /= (
            cluster_counts[nonempty]
            .float()
            .unsqueeze(1)
        )

        # Empty cluster recovery
        empty = torch.nonzero(
            ~nonempty,
            as_tuple=False
        ).flatten()

        if len(empty) > 0:

            min_dist = dist.min(
                dim=1
            ).values

            farthest = torch.argsort(
                min_dist,
                descending=True
            )

            used = set()

            p = 0

            for cluster_id in empty.tolist():

                while (
                    int(farthest[p]) in used
                ):
                    p += 1

                sample_id = int(
                    farthest[p]
                )

                used.add(sample_id)

                new_centroids[
                    cluster_id
                ] = x[sample_id]

                p += 1

        centroids = F.normalize(
            new_centroids,
            p=2,
            dim=1
        )

    # Final assignment
    dist = torch.cdist(
        x,
        centroids,
        p=2
    )

    min_dist, labels = torch.min(
        dist,
        dim=1
    )

    # One real image nearest to each centroid,
    # restricted to its own cluster.
    representatives = []

    for j in range(k):

        members = torch.nonzero(
            labels == j,
            as_tuple=False
        ).flatten()

        if len(members) == 0:
            raise RuntimeError(
                f"Empty final cluster {j}"
            )

        member_dist = dist[
            members,
            j
        ]

        best = members[
            torch.argmin(member_dist)
        ]

        representatives.append(
            int(best)
        )

    if len(set(representatives)) != k:
        raise RuntimeError(
            "K-Means representatives are not unique."
        )

    inertia = float(
        (min_dist ** 2)
        .mean()
        .item()
    )

    radius = float(
        min_dist.max().item()
    )

    return (
        representatives,
        inertia,
        radius
    )


# ============================================================
# Stage 1:
# Full ImageNet -> K-Means100
#
# Stage 2:
# K-Means100 -> lowest EL2N10
# ============================================================

candidate_rows = []
final_rows = []

class_statistics = []

start_time = time.time()

print("\nStarting class-wise selection...")

for c in tqdm(
    range(NUM_CLASSES),
    desc="Classes",
    unit="class"
):

    s = int(starts[c])
    e = int(ends[c])

    # Full class features
    x_cpu = load_feature_range(
        s,
        e
    )

    x = x_cpu.to(
        device,
        non_blocking=True
    )

    # -------------------------------
    # Stage 1: K-Means -> 100
    # -------------------------------

    reps_local, inertia, radius = run_kmeans(
        x,
        k=KMEANS_K,
        seed=SEED + c,
        max_iter=KMEANS_ITERS
    )

    # Convert local class positions
    # back to global ImageNet indices
    candidate_indices = [
        s + p
        for p in reps_local
    ]

    assert len(candidate_indices) == 100
    assert len(set(candidate_indices)) == 100

    # -------------------------------
    # Stage 2: EL2N -> 10
    # -------------------------------

    candidate_tensor = torch.tensor(
        candidate_indices,
        dtype=torch.long
    )

    candidate_el2n = el2n[
        candidate_tensor
    ]

    order = torch.argsort(
        candidate_el2n
    )

    final_indices = (
        candidate_tensor[
            order[:FINAL_K]
        ]
        .tolist()
    )

    final_set = set(
        final_indices
    )

    # Candidate records
    for cluster_id, idx in enumerate(
        candidate_indices
    ):
        candidate_rows.append({
            "global_index": idx,
            "class_id": c,
            "cluster_id": cluster_id,
            "el2n": float(
                el2n[idx]
            ),
            "selected_final_ipc10":
                idx in final_set,
        })

    # Final records
    for rank, idx in enumerate(
        final_indices
    ):
        final_rows.append({
            "global_index": idx,
            "class_id": c,
            "el2n_rank_within_candidate":
                rank + 1,
            "el2n": float(
                el2n[idx]
            ),
        })

    class_statistics.append({
        "class_id": c,
        "num_full_images": e - s,
        "kmeans_inertia": inertia,
        "kmeans_coverage_radius": radius,
        "candidate_el2n_mean":
            float(candidate_el2n.mean()),
        "final_el2n_mean":
            float(
                el2n[
                    torch.tensor(
                        final_indices
                    )
                ].mean()
            ),
    })

    del x, x_cpu

    if device.type == "cuda":
        torch.cuda.empty_cache()


elapsed = time.time() - start_time

# ============================================================
# Basic validation BEFORE expensive ImageFolder scan
# ============================================================

assert len(candidate_rows) == (
    NUM_CLASSES * KMEANS_K
)

assert len(final_rows) == (
    NUM_CLASSES * FINAL_K
)

assert (
    len({
        r["global_index"]
        for r in candidate_rows
    })
    == 100000
)

assert (
    len({
        r["global_index"]
        for r in final_rows
    })
    == 10000
)

print("\nSelection completed.")
print(
    "K-Means candidates:",
    len(candidate_rows)
)
print(
    "Final IPC10:",
    len(final_rows)
)

# ============================================================
# Attach filenames / WNIDs
# ============================================================

print("\nLoading ImageFolder paths...")

dataset = ImageFolder(
    TRAIN_DIR
)

assert len(dataset) == TOTAL

classes = dataset.classes


for row in candidate_rows:

    idx = row["global_index"]

    path, target = dataset.samples[
        idx
    ]

    if target != row["class_id"]:
        raise RuntimeError(
            f"Target mismatch at {idx}"
        )

    row["wnid"] = classes[target]
    row["filename"] = Path(
        path
    ).name
    row["path"] = path


for row in final_rows:

    idx = row["global_index"]

    path, target = dataset.samples[
        idx
    ]

    if target != row["class_id"]:
        raise RuntimeError(
            f"Target mismatch at {idx}"
        )

    row["wnid"] = classes[target]
    row["filename"] = Path(
        path
    ).name
    row["path"] = path


# ============================================================
# Save CSV files
# ============================================================

candidate_csv = (
    OUT_DIR /
    "kmeans_ipc100_manifest.csv"
)

final_csv = (
    OUT_DIR /
    "kmeans100_el2n_ipc10_manifest.csv"
)

stats_csv = (
    OUT_DIR /
    "class_statistics.csv"
)


with open(
    candidate_csv,
    "w",
    newline=""
) as f:

    fields = [
        "global_index",
        "class_id",
        "wnid",
        "filename",
        "path",
        "cluster_id",
        "el2n",
        "selected_final_ipc10",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(
        candidate_rows
    )


with open(
    final_csv,
    "w",
    newline=""
) as f:

    fields = [
        "global_index",
        "class_id",
        "wnid",
        "filename",
        "path",
        "el2n_rank_within_candidate",
        "el2n",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(
        final_rows
    )


with open(
    stats_csv,
    "w",
    newline=""
) as f:

    fields = [
        "class_id",
        "num_full_images",
        "kmeans_inertia",
        "kmeans_coverage_radius",
        "candidate_el2n_mean",
        "final_el2n_mean",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(
        class_statistics
    )


# ============================================================
# Summary
# ============================================================

mean_inertia = sum(
    x["kmeans_inertia"]
    for x in class_statistics
) / NUM_CLASSES

mean_radius = sum(
    x["kmeans_coverage_radius"]
    for x in class_statistics
) / NUM_CLASSES

candidate_all_el2n = torch.tensor([
    x["el2n"]
    for x in candidate_rows
])

final_all_el2n = torch.tensor([
    x["el2n"]
    for x in final_rows
])

summary = OUT_DIR / "summary.txt"

with open(summary, "w") as f:

    f.write(
        "K-Means100 -> EL2N10\n"
    )

    f.write(
        "=====================\n"
    )

    f.write(
        f"Full ImageNet: {TOTAL}\n"
    )

    f.write(
        f"Classes: {NUM_CLASSES}\n"
    )

    f.write(
        f"K-Means candidates/class: {KMEANS_K}\n"
    )

    f.write(
        f"Final EL2N/class: {FINAL_K}\n"
    )

    f.write(
        f"Candidate images: {len(candidate_rows)}\n"
    )

    f.write(
        f"Final images: {len(final_rows)}\n"
    )

    f.write(
        f"Seed: {SEED}\n"
    )

    f.write(
        f"K-Means iterations: {KMEANS_ITERS}\n"
    )

    f.write(
        f"Mean K-Means inertia: {mean_inertia:.8f}\n"
    )

    f.write(
        f"Mean coverage radius: {mean_radius:.8f}\n"
    )

    f.write(
        f"Candidate mean EL2N: "
        f"{candidate_all_el2n.mean().item():.8f}\n"
    )

    f.write(
        f"Final mean EL2N: "
        f"{final_all_el2n.mean().item():.8f}\n"
    )

    f.write(
        f"Selection time (sec): {elapsed:.2f}\n"
    )


print("\n============================================")
print("DONE")
print("============================================")

print(
    "K-Means IPC100:",
    candidate_csv
)

print(
    "K-Means100 -> EL2N IPC10:",
    final_csv
)

print(
    "Class statistics:",
    stats_csv
)

print(
    "Summary:",
    summary
)

print(
    f"\nMean K-Means inertia: "
    f"{mean_inertia:.6f}"
)

print(
    f"Mean coverage radius: "
    f"{mean_radius:.6f}"
)

print(
    f"Candidate mean EL2N: "
    f"{candidate_all_el2n.mean().item():.6f}"
)

print(
    f"Final mean EL2N: "
    f"{final_all_el2n.mean().item():.6f}"
)

print(
    f"Selection time: "
    f"{elapsed/60:.2f} min"
)
