"""
prepare_data.py
================
Local (Windows) replacement for the Colab data-download and split cells.

Responsibilities:
  1. Resolve project paths (no more /content/... hardcoding).
  2. Download the PlantVillage dataset from Kaggle (if not already present).
  3. Auto-detect the folder containing the 38 class subfolders.
  4. Split into train / val / test on disk under data/train, data/val, data/test.

Run directly:
    python src/prepare_data.py
"""

import os
import random
import shutil
from pathlib import Path

# --------------------------------------------------------------------------
# Paths — everything is resolved relative to the project root, so this works
# regardless of which directory VS Code's terminal happens to be in.
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

KAGGLE_DATASET = "abdallahalidev/plantvillage-dataset"

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15  # remainder (0.15) goes to test
IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

# Windows location for the Kaggle API credential file used by this project.
# The official kaggle CLI looks in %USERPROFILE%\.kaggle\kaggle.json by
# default; some setups (and the user's request here) instead point
# KAGGLE_CONFIG_DIR at C:/Users/<user>/.config/kaggle. We set the env var
# here so the kaggle package picks up whichever location actually has the
# file, without requiring the user to fight PATH/env issues manually.
WINDOWS_KAGGLE_CONFIG_DIR = Path.home() / ".config" / "kaggle"


def ensure_kaggle_credentials() -> None:
    """
    Make sure the `kaggle` package can find kaggle.json.

    Expected location on this machine:
        C:/Users/Soham Palnitkar/.config/kaggle/kaggle.json

    Falls back to the default ~/.kaggle/kaggle.json if present there instead.
    """
    default_dir = Path.home() / ".kaggle"

    if (WINDOWS_KAGGLE_CONFIG_DIR / "kaggle.json").exists():
        os.environ["KAGGLE_CONFIG_DIR"] = str(WINDOWS_KAGGLE_CONFIG_DIR)
        print(f"Using Kaggle credentials from: {WINDOWS_KAGGLE_CONFIG_DIR}")
    elif (default_dir / "kaggle.json").exists():
        os.environ["KAGGLE_CONFIG_DIR"] = str(default_dir)
        print(f"Using Kaggle credentials from: {default_dir}")
    else:
        raise FileNotFoundError(
            "kaggle.json not found.\n"
            f"  Expected at: {WINDOWS_KAGGLE_CONFIG_DIR / 'kaggle.json'}\n"
            f"  or:          {default_dir / 'kaggle.json'}\n\n"
            "Get your API token from https://www.kaggle.com/settings -> "
            "'Create New Token', then place the downloaded kaggle.json in "
            "one of the folders above.\n"
            'PowerShell:\n'
            '  mkdir "$env:USERPROFILE\\.config\\kaggle" -Force\n'
            '  move "$env:USERPROFILE\\Downloads\\kaggle.json" '
            '"$env:USERPROFILE\\.config\\kaggle\\kaggle.json"'
        )


def download_dataset(force: bool = False) -> None:
    """Download + unzip the PlantVillage dataset via the Kaggle API."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not force and any(RAW_DIR.iterdir()):
        print(f"Raw data already present at {RAW_DIR} — skipping download.")
        return

    ensure_kaggle_credentials()

    # Import here (after credentials/env var are set) so kaggle's module-level
    # auth check succeeds.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {KAGGLE_DATASET} to {RAW_DIR} ...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(RAW_DIR), unzip=True, quiet=False)
    print("Download complete.")


def find_image_root(search_root: Path) -> Path:
    """
    Auto-detect the folder containing the most class subfolders with images
    (mirrors the Colab notebook's auto-detect logic). The PlantVillage
    Kaggle archive nests three variants (color/grayscale/segmented); we want
    the "color" variant for real-world-looking training data.
    """
    best_root, best_count = None, 0

    for root, dirs, _files in os.walk(search_root):
        img_dirs = []
        for d in dirs:
            sub = Path(root) / d
            try:
                has_imgs = any(f.suffix in IMG_EXTS for f in sub.iterdir() if f.is_file())
            except OSError:
                has_imgs = False
            if has_imgs:
                img_dirs.append(d)
        if len(img_dirs) > best_count:
            best_count = len(img_dirs)
            best_root = Path(root)

    if best_root is None:
        raise ValueError(f"Could not find image class folders under {search_root}.")

    # Prefer the "color" variant if multiple candidates exist at the same depth.
    color_candidate = None
    for root, dirs, _files in os.walk(search_root):
        if Path(root).name.lower() == "color":
            color_candidate = Path(root)
            break
    if color_candidate is not None:
        best_root = color_candidate

    print(f"Found IMAGE_ROOT: {best_root}  ({best_count} classes)")
    return best_root


def split_dataset(image_root: Path) -> None:
    """Split image_root's class folders into data/train, data/val, data/test."""
    random.seed(SEED)

    for split in ("train", "val", "test"):
        (DATA_DIR / split).mkdir(parents=True, exist_ok=True)

    class_dirs = sorted([d for d in image_root.iterdir() if d.is_dir()])
    print(f"Splitting {len(class_dirs)} classes...")

    total = 0
    for class_dir in class_dirs:
        images = [f for f in class_dir.iterdir() if f.suffix in IMG_EXTS]
        random.shuffle(images)
        n = len(images)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }
        for split, imgs in splits.items():
            dest = DATA_DIR / split / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for img in imgs:
                shutil.copy2(img, dest / img.name)
        total += n

    print(f"Split complete — {total:,} total images")
    for split in ("train", "val", "test"):
        split_dir = DATA_DIR / split
        n = sum(len(list((split_dir / c).iterdir())) for c in os.listdir(split_dir))
        print(f"  {split:6s}: {n:,}")


def prepare(force_download: bool = False) -> Path:
    """Full pipeline: download (if needed) + split. Returns DATA_DIR."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Already split? Skip everything.
    if (DATA_DIR / "train").exists() and any((DATA_DIR / "train").iterdir()):
        print(f"Train/val/test split already exists at {DATA_DIR} — skipping.")
        return DATA_DIR

    download_dataset(force=force_download)
    image_root = find_image_root(RAW_DIR)
    split_dataset(image_root)
    return DATA_DIR


if __name__ == "__main__":
    prepare()
