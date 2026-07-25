"""
setup.py
========
Two jobs in one file:

1. Standard setuptools packaging, so `pip install -e .` works and the
   project's `src/`, `api/`, `app/` modules are importable from anywhere.

2. A one-shot environment bootstrapper for a fresh Windows machine:
       python setup.py bootstrap
   requirements.txt already points pip at the PyTorch CUDA 12.1 wheel index
   (via --extra-index-url), so this just runs `pip install -r
   requirements.txt` and then verifies CUDA is actually visible to torch —
   works fine on your RTX 4060 / CUDA 13.1 driver, since a CUDA 12.1 wheel
   only requires a driver new enough to support CUDA 12.1 (yours is newer).

Usage:
    python setup.py bootstrap     # fresh machine: installs everything incl. torch+CUDA
    pip install -e .              # standard editable install (assumes torch already installed)
"""

import subprocess
import sys
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent


def bootstrap():
    """Install everything from requirements.txt (includes CUDA 12.1 torch)."""
    print("=== Installing dependencies from requirements.txt (includes CUDA 12.1 PyTorch) ===")
    req_file = ROOT / "requirements.txt"
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-r", str(req_file),
    ])

    print("\n=== Verifying CUDA availability ===")
    subprocess.check_call([
        sys.executable, "-c",
        "import torch; print('PyTorch:', torch.__version__); "
        "print('CUDA available:', torch.cuda.is_available()); "
        "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')",
    ])

    print("\nBootstrap complete. Next: python run.py")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "bootstrap":
    bootstrap()
    sys.exit(0)

# --- Standard setuptools packaging (skipped when arg is "bootstrap") ---
setup(
    name="plant-disease-detector",
    version="1.0.0",
    description="EfficientNetB3 + Grad-CAM plant disease classifier (PlantVillage dataset)",
    author="Soham Palnitkar",
    python_requires=">=3.10,<3.12",
    packages=find_packages(include=["src", "src.*", "api", "api.*", "app", "app.*"]),
    install_requires=[
        # Torch/torchvision are intentionally excluded here — install them
        # first via `python setup.py bootstrap` (CUDA 12.1 build) since pip's
        # normal resolver can't be pointed at a custom index from
        # install_requires alone.
        "fastapi",
        "uvicorn[standard]",
        "python-multipart",
        "streamlit",
        "requests",
        "pillow",
        "opencv-python-headless",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "kaggle",
        "mlflow",
    ],
)
