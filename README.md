# Face Recognition — Deployment-Ready Project

MobileNetV2 + ArcFace face recognition pipeline, refactored from the
Milestone 1 & 2 notebook into a clean, deployment-ready structure.

## Project structure

```
face_recognition/
│
├── config/
│   ├── __init__.py
│   └── config.py           ← ALL paths, hyperparameters, and constants
│
├── src/
│   ├── __init__.py
│   ├── dataset.py          ← FaceDataset, DataLoader factory
│   ├── model.py            ← MobileNetV2 + ArcFaceClassifier
│   ├── trainer.py          ← train_one_epoch, evaluate, train()
│   └── inference.py        ← get_predictions, benchmark_inference
│
├── utils/
│   ├── __init__.py
│   ├── image_utils.py      ← analyze_image, detect_and_crop_face, preprocess_and_save
│   ├── augmentation.py     ← augment_image, balance_training_class
│   ├── metrics.py          ← compute_far_frr, verification_evaluation
│   └── visualization.py    ← all plot helpers (save to plots/)
│
├── scripts/
│   ├── preprocess.py       ← Milestone 1: scan → filter → split → crop → balance
│   ├── train.py            ← Milestone 2: build model → train → save checkpoint
│   └── evaluate.py         ← Milestone 2: load checkpoint → metrics → plots → report
│
├── data/                   ← (empty) place raw LFW data here or point DATASET_PATH
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your dataset path in config/config.py (DATASET_PATH)

# 3. Preprocess (Milestone 1)
python scripts/preprocess.py

# 4. Train (Milestone 2)
python scripts/train.py

# 5. Evaluate (Milestone 2)
python scripts/evaluate.py
```

## Configuration

All tuneable values are in **`config/config.py`**. No other file needs
editing for a standard training run:

| Variable | Default | Description |
|---|---|---|
| `DATASET_PATH` | `...lfw-deepfunneled` | Path to raw LFW folder |
| `MIN_IMAGES_PER_PERSON` | `20` | Minimum images to keep an identity |
| `TARGET_MIN_IMAGES` | `30` | Augment training classes below this |
| `NUM_EPOCHS` | `15` | Total training epochs |
| `WARM_UP_EPOCHS` | `4` | Epochs with backbone frozen |
| `EMBEDDING_DIM` | `512` | L2-normalised embedding size |
| `MAX_TRAIN_SAMPLES` | `5000` | Cap training samples (CPU speed) |

## Output files

After running all three scripts:

```
label_map.csv                    person ↔ label index
train_split.csv / val_split.csv / test_split.csv
lfw_preprocessed/                face-cropped uint8 PNGs
lfw_train_augmented/             augmented training images
face_recognition_model_v2.pth   best model checkpoint
plots/
  identity_distribution.png
  image_quality_analysis.png
  class_imbalance.png
  balance_before_after.png
  training_curves_v2.png
  confusion_matrix_v2.png
  verification_analysis_v2.png
  tsne_embeddings.png
```
