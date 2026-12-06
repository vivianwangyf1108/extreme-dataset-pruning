# Two-Stage Data Selection for Extreme Dataset Pruning

**Yen-Fen Wang | Faculty-supervised research | Work in progress**

This project investigates how sample easiness and feature-space representativeness interact under extreme data budgets. It studies whether the order of selection changes classification accuracy when the number of images per class (IPC) is fixed.

> Ongoing research project. Preliminary research results and code are presented for research documentation; public release requires approval.

## Research question

At IPC10, should we prioritize easy-to-learn samples or coverage of feature space? Does the trade-off change with a larger budget?

## Methods

- **Pure easiness:** retain the lowest EL2N scores within each class.
- **Pure representativeness:** select ten images per class using K-Means or K-Center.
- **Quality-first (E → R):** start with an EL2N-selected IPC100 candidate set, then select ten representatives per class.
- **Structure-first (R → E):** choose 100 candidates per class using K-Means or K-Center, then retain the ten lowest-EL2N candidates.

The scripts use pretrained ResNet-18 features (512 dimensions, L2-normalized). IPC10 retains 10,000 images across 1,000 classes.

## Preliminary evaluation

| Method | Final Top-1 | Final Top-5 |
|---|---:|---:|
| Pure EL2N | 12.042% | 24.164% |
| EL2N100 → K-Means10 | 11.290% | 23.556% |
| K-Means100 → EL2N10 | 10.676% | 22.518% |
| EL2N100 → K-Center10 | 9.542% | 20.952% |
| Pure K-Means | 7.418% | 17.218% |
| K-Center100 → EL2N10 | 4.912% | 12.412% |
| Pure K-Center | 0.960% | 3.386% |

The previous experimental records cites a paper EL2N benchmark of 12.20% Top-1 (external reference, not independently verified here).

![IPC10 Top-1 comparison](figures/ipc10_top1.png)

![IPC10 validation history](figures/ipc10_validation.png)

Historical experiment settings confirmed in the logs: ImageNet-1K, ResNet-18, hard labels, AdamW (initial learning rate 0.001, weight decay 0.01), cosine learning rate, batch size 128, 300 epochs, IPC10. The seven final validation results are extracted from the original logs at epoch index 299 (300 completed epochs); Top-1 agrees with the previous experimental records to its reported rounding. The Pure EL2N baseline used the upstream Hugging Face IPC10 subset and resumed from Colab in WSL. The remaining methods used local subsets. The results suggest that easiness may be particularly important at IPC10; they do not establish a general advantage at other budgets. Full data integrity and class mapping were not independently audited, and no repeated-seed variance or new training run is reported. See [results provenance](results/README.md).

## Repository layout

- `tools/`: recovered feature extraction, selection, mapping verification and dataset-building scripts.
- `configs/`: recovered hard-label evaluation configuration.
- `patches/`: local changes to the upstream training framework and original commit identifier.
- `results/`: historical final metrics, validation history and selected original log evidence.
- `figures/`: plots of the verified historical validation results.
- `ACKNOWLEDGMENTS.md`: upstream sources and disclosure restrictions.

## Reproduction notes

The scripts were recovered from the original WSL research workspace. Absolute personal paths were replaced by relative output paths and the `IMAGENET_TRAIN_DIR` environment variable. All ten scripts pass Python syntax parsing; end-to-end execution has not been repeated. The full upstream package, ImageNet data, EL2N score files, feature caches and checkpoints are not bundled. Use authorized data access and review upstream instructions and license before installation or redistribution.

Example selection commands, from this repository root after installing compatible dependencies in a Python 3.12 environment:

```bash
pip install -r requirements.txt
export IMAGENET_TRAIN_DIR=/path/to/imagenet/train
# CUDA required for full feature extraction
python tools/extract_full_imagenet_features.py
python tools/pure_kmeans_ipc10.py
python tools/pure_kcenter_ipc10.py
# Quality-first uses the upstream Hugging Face IPC100 dataset
python tools/el2n_kmeans.py
python tools/el2n_kcenter.py
# Structure-first additionally requires data/imagenet-data-score.pt
python tools/verify_el2n_mapping.py
python tools/kmeans100_el2n10.py
python tools/build_kmeans100_el2n_ipc10_dataset.py
python tools/kcenter100_el2n10.py
python tools/build_kcenter100_el2n_ipc10_dataset.py
```

The scripts assume the original ImageNet class/index ordering and expected score/cache formats. The mapping check samples classes rather than certifying all images. Only load trusted score and checkpoint files. For evaluation, use a separate checkout of the upstream framework at the recorded commit, review the local patch and configuration, and follow its installation and training instructions. The patch enables checkpoint saving/resume, optional W&B tracking, and a dataset compatibility argument. Exact package versions and complete training commands remain to be recovered from the original environment/logs.

## Research contribution and future work

My research contributions include literature review, method reproduction, experimental design, implementation and analysis under faculty supervision. This work builds on the cited upstream benchmark, not a new implementation of the entire framework. Future work includes IPC50/100, candidate-pool size and coverage analysis, and adaptive class-wise budgets.
