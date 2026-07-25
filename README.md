# Plant Disease Detector

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.1-ee4c2c)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-served-009688)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](#license)

EfficientNetB3 image classifier for plant leaf disease detection, trained on
the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
(38 classes), with Grad-CAM explainability, a FastAPI inference service, and
a Streamlit UI. Runs locally on Windows with an NVIDIA GPU via CUDA — no
Colab required.

## Features

- EfficientNetB3 transfer learning (classifier head fine-tuned, backbone frozen)
- Grad-CAM heatmaps showing what the model is looking at
- FastAPI backend (`/predict`, `/predict/gradcam`) with automatic docs at `/docs`
- Streamlit frontend for drag-and-drop image analysis
- Dockerized API + UI (optional, for deployment)
- One-command pipeline (`python run.py`): download data -> split -> train -> save -> visualize

## Project Structure

```
plant-disease-detector/
├── src/
│   ├── train.py          # training loop, saves models/best_model.pt
│   ├── gradcam.py         # Grad-CAM implementation
│   ├── predict.py         # inference on a single image (CLI + shared by API)
│   └── prepare_data.py    # Kaggle download + train/val/test split
├── api/
│   └── main.py             # FastAPI service
├── app/
│   └── streamlit_app.py    # Streamlit frontend
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.streamlit
│   └── docker-compose.yml
├── models/                 # best_model.pt, class_names.json (gitignored)
├── data/                   # dataset (gitignored)
├── outputs/                 # Grad-CAM images, etc. (gitignored)
├── tests/
│   └── test_api.py
├── notebooks/
│   └── PlantDisease_Colab_v2.ipynb   # original Colab notebook, kept for reference
├── run.py                    # one-command pipeline
├── setup.py                  # environment bootstrap + packaging
├── requirements.txt
└── .gitignore
```

## Requirements

- Windows 10/11
- NVIDIA GPU with CUDA support (tested on RTX 4060 8GB, driver supporting CUDA 13.1)
- Python 3.10 or 3.11
- A free [Kaggle](https://www.kaggle.com/) account and API token

## Setup

### 1. Get a Kaggle API token

Go to [kaggle.com/settings](https://www.kaggle.com/settings) → **Create New Token**.
This downloads `kaggle.json`. Place it at:

```
C:\Users\<you>\.config\kaggle\kaggle.json
```

(PowerShell)

```powershell
mkdir "$env:USERPROFILE\.config\kaggle" -Force
move "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.config\kaggle\kaggle.json"
```

### 2. Create a virtual environment and install dependencies

```powershell
python -m venv venv
venv\Scripts\activate
python setup.py bootstrap
```

`setup.py bootstrap` installs PyTorch built for CUDA 12.1 (works with the
CUDA 13.1 driver — it only needs a driver new enough for CUDA 12.1, which
yours is) plus every other dependency pinned in `requirements.txt`.

### 3. Run the full pipeline

```powershell
python run.py
```

This downloads PlantVillage via the Kaggle API, splits it 70/15/15 into
`data/train`, `data/val`, `data/test`, trains EfficientNetB3 for 5 epochs,
saves `models/best_model.pt`, and writes Grad-CAM visualisations to
`outputs/gradcam_samples.png`.

Options:

```powershell
python run.py --epochs 10 --batch-size 16   # more epochs, smaller batch (safer on 8GB VRAM)
```

### 4. Serve the model

In one terminal:

```powershell
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

In a second terminal:

```powershell
streamlit run app/streamlit_app.py
```

Open the Streamlit URL it prints (usually `http://localhost:8501`), upload a
leaf image, and view predictions plus the Grad-CAM overlay. API docs are at
`http://localhost:8000/docs`.

## Docker (optional)

```powershell
docker compose -f docker/docker-compose.yml up --build
```

Requires `models/best_model.pt` to already exist locally (mounted read-only
into the API container). Serves the API on `:8000` and the UI on `:8501`.

## Testing

```powershell
pytest tests/ -v
```

## Notes on the GPU / CUDA setup

- Your RTX 4060 has 8GB VRAM. The default `--batch-size 32` fits comfortably
  for EfficientNetB3 at 224×224 with mixed precision; drop to `16` if you hit
  `CUDA out of memory`.
- `torch.cuda.amp.autocast` + `GradScaler` are used for mixed-precision
  training, which roughly halves VRAM usage and speeds up training on
  Ampere/Ada GPUs like the 4060.
- CUDA 13.1 (your driver) is backward compatible with CUDA 12.1 wheels — you
  do not need to install a separate CUDA toolkit; the PyTorch wheel bundles
  its own CUDA runtime.

## License

MIT
