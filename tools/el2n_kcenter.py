import os
import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from datasets import load_dataset
from tqdm import tqdm


# ============================================================
# Settings
# ============================================================

DATASET_NAME = "he-yang/2025-rethinkdc-imagenet-el2n-ipc-100"

OUTPUT_DIR = Path(
    "data/el2n_kcenter_ipc10"
)

CACHE_DIR = Path(
    "coreset_cache"
)

IPC_OUT = 10
BATCH_SIZE = 128
NUM_WORKERS = 4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Dataset wrapper for feature extraction
# ============================================================

class FeatureDataset(Dataset):
    def __init__(self, hf_dataset, transform):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        image = item["image"].convert("RGB")
        label = int(item["class_id"])

        image = self.transform(image)

        return image, label, idx


# ============================================================
# Feature extraction
# ============================================================

def extract_features(dataset):

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    feature_file = CACHE_DIR / "el2n_ipc100_resnet18_features.pt"

    # 如果之前抽過 feature，就不要重算
    if feature_file.exists():
        print(f"\nFound cached features:")
        print(feature_file)

        data = torch.load(
            feature_file,
            map_location="cpu",
            weights_only=False
        )

        return (
            data["features"],
            data["labels"],
            data["indices"]
        )

    print("\nLoading pretrained ResNet-18...")

    weights = ResNet18_Weights.DEFAULT

    model = resnet18(weights=weights)

    # 拿掉最後 classification layer
    # 原本輸出 1000 classes
    # 現在輸出 512-d feature
    model.fc = nn.Identity()

    model = model.to(DEVICE)
    model.eval()

    transform = weights.transforms()

    feature_dataset = FeatureDataset(
        dataset,
        transform
    )

    loader = DataLoader(
        feature_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    all_features = []
    all_labels = []
    all_indices = []

    print("\nExtracting features...")

    with torch.inference_mode():

        for images, labels, indices in tqdm(loader):

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            features = model(images)

            # Normalize feature
            features = F.normalize(
                features,
                p=2,
                dim=1
            )

            all_features.append(
                features.cpu()
            )

            all_labels.append(
                labels.cpu()
            )

            all_indices.append(
                indices.cpu()
            )

    features = torch.cat(all_features)
    labels = torch.cat(all_labels)
    indices = torch.cat(all_indices)

    print("\nFeature shape:", features.shape)
    print("Label shape:", labels.shape)

    torch.save(
        {
            "features": features,
            "labels": labels,
            "indices": indices
        },
        feature_file
    )

    print("\nFeatures saved to:")
    print(feature_file)

    return features, labels, indices


# ============================================================
# k-center greedy
# ============================================================

def kcenter_select(features, k):

    """
    features:
        [N, 512]
        已經 L2 normalized

    回傳:
        selected local indices
        coverage radius
    """

    # --------------------------------------------------------
    # 第一個 sample：
    # 選離 class feature mean 最近的圖片
    # --------------------------------------------------------

    mean_feature = features.mean(dim=0)

    mean_feature = F.normalize(
        mean_feature.unsqueeze(0),
        dim=1
    ).squeeze(0)

    similarities = features @ mean_feature

    first = torch.argmax(similarities).item()

    selected = [first]

    # cosine distance = 1 - cosine similarity
    min_dist = 1.0 - (
        features @ features[first]
    )

    # --------------------------------------------------------
    # 接下來每次選：
    # 離目前 selected set 最遠的 sample
    # --------------------------------------------------------

    for _ in range(1, k):

        next_idx = torch.argmax(
            min_dist
        ).item()

        selected.append(next_idx)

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
# Main
# ============================================================

def main():

    print("======================================")
    print(" EL2N + K-Center Coreset Selection")
    print("======================================")

    print("\nDevice:", DEVICE)

    print("\nLoading:")
    print(DATASET_NAME)

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        cache_dir=str(CACHE_DIR / "hf")
    )

    print("\nDataset size:", len(dataset))
    print("Features:", dataset.features)

    features, labels, indices = extract_features(
        dataset
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_records = []

    coverage_radii = []

    unique_classes = sorted(
        labels.unique().tolist()
    )

    print("\nNumber of classes:", len(unique_classes))

    print("\nRunning class-wise k-center...")

    for class_id in tqdm(unique_classes):

        mask = labels == class_id

        class_positions = torch.where(
            mask
        )[0]

        class_features = features[
            class_positions
        ]

        class_dataset_indices = indices[
            class_positions
        ]

        if len(class_features) < IPC_OUT:
            raise RuntimeError(
                f"Class {class_id} only has "
                f"{len(class_features)} images."
            )

        selected_local, radius = (
            kcenter_select(
                class_features,
                IPC_OUT
            )
        )

        coverage_radii.append(radius)

        class_dir = (
            OUTPUT_DIR /
            f"{class_id:04d}"
        )

        class_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for rank, local_idx in enumerate(
            selected_local
        ):

            dataset_idx = int(
                class_dataset_indices[
                    local_idx
                ]
            )

            item = dataset[dataset_idx]

            image = (
                item["image"]
                .convert("RGB")
            )

            filename = (
                f"sel_{rank:02d}_"
                f"idx_{dataset_idx}.png"
            )

            output_path = (
                class_dir /
                filename
            )

            image.save(output_path)

            selected_records.append(
                {
                    "class_id": class_id,
                    "rank": rank,
                    "dataset_index": dataset_idx,
                    "file": str(output_path),
                    "coverage_radius":
                        radius
                }
            )

    # --------------------------------------------------------
    # Save selection metadata
    # --------------------------------------------------------

    csv_file = (
        OUTPUT_DIR /
        "selection.csv"
    )

    with open(
        csv_file,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "rank",
                "dataset_index",
                "file",
                "coverage_radius"
            ]
        )

        writer.writeheader()
        writer.writerows(
            selected_records
        )

    mean_radius = (
        sum(coverage_radii) /
        len(coverage_radii)
    )

    print("\n======================================")
    print(" Finished")
    print("======================================")

    print(
        "Selected images:",
        len(selected_records)
    )

    print(
        "Expected:",
        1000 * IPC_OUT
    )

    print(
        "Mean coverage radius:",
        mean_radius
    )

    print(
        "\nDataset saved to:"
    )

    print(OUTPUT_DIR)

    print(
        "\nMetadata saved to:"
    )

    print(csv_file)


if __name__ == "__main__":
    main()

