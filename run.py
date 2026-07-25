"""
run.py
======
One-command pipeline: download PlantVillage dataset via Kaggle -> split
train/val/test -> train EfficientNetB3 for N epochs -> save model ->
generate Grad-CAM visualisations -> print a summary.

Usage:
    python run.py
    python run.py --epochs 10 --batch-size 16
    python run.py --skip-download   # if data/train already exists
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from prepare_data import prepare, DATA_DIR, MODELS_DIR, OUTPUTS_DIR  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Run the full plant disease detector pipeline.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-gradcam", action="store_true")
    args = parser.parse_args()

    t_start = time.time()

    print("=" * 70)
    print("STEP 1/3: Preparing data (download + split)")
    print("=" * 70)
    prepare()

    print("\n" + "=" * 70)
    print("STEP 2/3: Training model")
    print("=" * 70)
    # Import train lazily (after prepare_data's env var side effects, and so
    # torch/torchvision only get imported once dataset prep has succeeded).
    import train as train_module
    sys.argv = [
        "train.py",
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--num-workers", str(args.num_workers),
    ]
    if args.skip_gradcam:
        sys.argv.append("--skip-gradcam")
    train_module.main()

    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Total time     : {elapsed / 60:.1f} min")
    print(f"Data           : {DATA_DIR}")
    print(f"Model          : {MODELS_DIR / 'best_model.pt'}")
    print(f"Class names    : {MODELS_DIR / 'class_names.json'}")
    print(f"Training curves: {MODELS_DIR / 'training_curves.png'}")
    if not args.skip_gradcam:
        print(f"Grad-CAM       : {OUTPUTS_DIR / 'gradcam_samples.png'}")
    print("\nNext steps:")
    print("  uvicorn api.main:app --reload          # start the API")
    print("  streamlit run app/streamlit_app.py     # start the UI (separate terminal)")


if __name__ == "__main__":
    main()
