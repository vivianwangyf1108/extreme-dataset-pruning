import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights
from datasets import load_dataset
from tqdm import tqdm


HF_DATASET = "he-yang/2025-rethinkdc-imagenet-el2n-ipc-100"

OUT_DIR = Path(
    "data/el2n_kmeans_ipc10"
)

FEATURE_CACHE = Path(
    "data/el2n_ipc100_resnet18_features.pt"
)

BATCH_SIZE = 128
NUM_WORKERS = 4
K = 10
SEED = 1234

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HFDatasetWrapper(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        row = self.dataset[idx]
        image = row["image"].convert("RGB")
        label = int(row["class_id"])

        return self.transform(image), label, idx


def extract_features(dataset):
    weights = ResNet18_Weights.DEFAULT

    transform = weights.transforms()

    model = models.resnet18(weights=weights)
    model.fc = nn.Identity()
    model = model.to(DEVICE)
    model.eval()

    wrapped = HFDatasetWrapper(dataset, transform)

    loader = DataLoader(
        wrapped,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    all_features = []
    all_labels = []
    all_indices = []

    print("Extracting ResNet-18 features...")
    print("Device:", DEVICE)

    with torch.no_grad():
        for images, labels, indices in tqdm(loader):
            images = images.to(DEVICE, non_blocking=True)

            features = model(images)

            # L2 normalization
            features = torch.nn.functional.normalize(
                features, p=2, dim=1
            )

            all_features.append(features.cpu())
            all_labels.append(labels.cpu())
            all_indices.append(indices.cpu())

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    indices = torch.cat(all_indices, dim=0)

    return features, labels, indices


def kmeans_select(x, k=10, seed=1234, max_iter=100):
    """
    x: [N, D], already L2 normalized

    Return:
        representative local indices
        coverage radius
        kmeans inertia
    """

    x = x.float().cpu()

    n = x.shape[0]

    generator = torch.Generator()
    generator.manual_seed(seed)

    # ------------------------------------------------------
    # K-Means++ initialization
    # ------------------------------------------------------

    first_idx = torch.randint(
        0, n, (1,), generator=generator
    ).item()

    centers = [x[first_idx]]

    for _ in range(1, k):

        current_centers = torch.stack(centers)

        dist_sq = torch.cdist(
            x, current_centers, p=2
        ).pow(2)

        min_dist_sq = dist_sq.min(dim=1).values

        total = min_dist_sq.sum()

        if total <= 1e-12:
            next_idx = torch.randint(
                0, n, (1,), generator=generator
            ).item()
        else:
            probs = min_dist_sq / total

            next_idx = torch.multinomial(
                probs,
                num_samples=1,
                generator=generator,
            ).item()

        centers.append(x[next_idx])

    centers = torch.stack(centers)

    # ------------------------------------------------------
    # Lloyd iterations
    # ------------------------------------------------------

    for _ in range(max_iter):

        distances = torch.cdist(
            x, centers, p=2
        ).pow(2)

        assignments = distances.argmin(dim=1)

        new_centers = []

        for cluster_id in range(k):

            mask = assignments == cluster_id
            members = x[mask]

            if members.shape[0] == 0:

                # empty cluster:
                # reinitialize with currently worst represented point

                nearest_dist = distances.min(dim=1).values
                farthest_idx = nearest_dist.argmax()

                new_center = x[farthest_idx]

            else:
                new_center = members.mean(dim=0)

            new_centers.append(new_center)

        new_centers = torch.stack(new_centers)

        shift = torch.norm(
            new_centers - centers
        ).item()

        centers = new_centers

        if shift < 1e-6:
            break

    # ------------------------------------------------------
    # Final cluster assignment
    # ------------------------------------------------------

    distances = torch.cdist(
        x, centers, p=2
    ).pow(2)

    assignments = distances.argmin(dim=1)

    representatives = []
    used = set()

    for cluster_id in range(k):

        member_indices = torch.where(
            assignments == cluster_id
        )[0]

        if len(member_indices) > 0:

            member_distances = distances[
                member_indices,
                cluster_id
            ]

            order = torch.argsort(member_distances)

            selected = None

            for pos in order:
                idx = member_indices[pos].item()

                if idx not in used:
                    selected = idx
                    break

        else:

            # extremely rare fallback
            order = torch.argsort(
                distances[:, cluster_id]
            )

            selected = None

            for idx_tensor in order:
                idx = idx_tensor.item()

                if idx not in used:
                    selected = idx
                    break

        used.add(selected)
        representatives.append(selected)

    representatives = torch.tensor(
        representatives,
        dtype=torch.long
    )

    # ------------------------------------------------------
    # K-Means inertia
    # ------------------------------------------------------

    min_sq_dist = distances.min(dim=1).values

    inertia = min_sq_dist.mean().item()

    # ------------------------------------------------------
    # Coverage radius
    #
    # Same idea used for previous K-Center experiment:
    # cosine distance to nearest selected real image
    # ------------------------------------------------------

    selected_features = x[representatives]

    cosine_similarity = x @ selected_features.T

    cosine_distance = 1.0 - cosine_similarity

    nearest_selected_distance = cosine_distance.min(
        dim=1
    ).values

    coverage_radius = nearest_selected_distance.max().item()

    return representatives, coverage_radius, inertia


def main():

    torch.manual_seed(SEED)

    print("Loading:")
    print(HF_DATASET)

    dataset = load_dataset(
        HF_DATASET,
        split="train"
    )

    print("Dataset size:", len(dataset))

    # ------------------------------------------------------
    # Feature cache
    # ------------------------------------------------------

    if FEATURE_CACHE.exists():

        print()
        print("Loading cached features:")
        print(FEATURE_CACHE)

        cache = torch.load(
            FEATURE_CACHE,
            map_location="cpu"
        )

        features = cache["features"]
        labels = cache["labels"]
        indices = cache["indices"]

    else:

        features, labels, indices = extract_features(
            dataset
        )

        print()
        print("Saving feature cache:")
        print(FEATURE_CACHE)

        torch.save(
            {
                "features": features,
                "labels": labels,
                "indices": indices,
            },
            FEATURE_CACHE,
        )

    print()
    print("Feature shape:", features.shape)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    selection_rows = []

    coverage_values = []
    inertia_values = []

    classes = sorted(
        labels.unique().tolist()
    )

    print()
    print("Running class-wise K-Means...")

    for class_id in tqdm(classes):

        class_mask = labels == class_id

        class_positions = torch.where(
            class_mask
        )[0]

        class_features = features[
            class_positions
        ]

        representative_local_indices, coverage, inertia = (
            kmeans_select(
                class_features,
                k=K,
                seed=SEED + int(class_id),
            )
        )

        coverage_values.append(coverage)
        inertia_values.append(inertia)

        representative_positions = class_positions[
            representative_local_indices
        ]

        class_dir = OUT_DIR / f"{int(class_id):04d}"

        class_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for rank, position in enumerate(
            representative_positions.tolist()
        ):

            dataset_index = int(
                indices[position].item()
            )

            row = dataset[dataset_index]

            image = row["image"].convert("RGB")

            filename = (
                f"{rank:02d}_"
                f"src_{dataset_index:06d}.png"
            )

            save_path = class_dir / filename

            image.save(
                save_path,
                format="PNG"
            )

            selection_rows.append(
                {
                    "class_id": int(class_id),
                    "rank": rank,
                    "dataset_index": dataset_index,
                    "filename": filename,
                }
            )

    csv_path = OUT_DIR / "selection.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "rank",
                "dataset_index",
                "filename",
            ],
        )

        writer.writeheader()
        writer.writerows(selection_rows)

    print()
    print("========================================")
    print("K-Means selection finished")
    print("========================================")

    print(
        "Selected images:",
        len(selection_rows)
    )

    print(
        "Expected:",
        1000 * K
    )

    print(
        "Mean coverage radius:",
        sum(coverage_values)
        / len(coverage_values)
    )

    print(
        "Mean K-Means inertia:",
        sum(inertia_values)
        / len(inertia_values)
    )

    print(
        "Dataset saved to:",
        OUT_DIR
    )

    print(
        "Metadata saved to:",
        csv_path
    )

    print(
        "Feature cache:",
        FEATURE_CACHE
    )


if __name__ == "__main__":
    main()
