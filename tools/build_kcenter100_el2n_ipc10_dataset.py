import csv
from pathlib import Path

from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

MANIFEST = Path(
    "data/kcenter100_el2n_ipc10/"
    "kcenter100_el2n_ipc10_manifest.csv"
)

OUT_DIR = Path(
    "data/kcenter100_el2n_ipc10_hard"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(MANIFEST, newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 10000

counts = {c: 0 for c in range(1000)}

print("Building 224x224 IPC10 dataset...")

for row in tqdm(rows, unit="img"):
    class_id = int(row["class_id"])
    src = Path(row["path"])

    class_dir = OUT_DIR / f"{class_id:04d}"
    class_dir.mkdir(parents=True, exist_ok=True)

    dst = class_dir / f"{src.stem}.png"

    with Image.open(src) as img:
        img = img.convert("RGB")
        img = img.resize(
            (224, 224),
            resample=Image.Resampling.BILINEAR
        )
        img.save(dst, format="PNG")

    counts[class_id] += 1

assert all(v == 10 for v in counts.values())

print("\nDONE")
print("Output:", OUT_DIR)
print("Images:", sum(counts.values()))
print("Classes:", len(counts))
print("Images/class:", min(counts.values()), "-", max(counts.values()))
