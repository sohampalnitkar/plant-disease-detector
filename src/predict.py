"""
predict.py
==========
Load the trained checkpoint and run inference (+ optional Grad-CAM) on a
single image. Shared by the FastAPI service (api/main.py) and usable
standalone from the CLI.

CLI usage:
    python src/predict.py --image path/to/leaf.jpg
    python src/predict.py --image path/to/leaf.jpg --gradcam
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from prepare_data import MODELS_DIR, OUTPUTS_DIR
from gradcam import GradCAM, overlay_cam

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model_shell(num_classes: int, dropout: float) -> nn.Module:
    """Same architecture as train.py's build_model, but without pretrained
    download (weights get overwritten by the checkpoint immediately after)."""
    model = models.efficientnet_b3(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.Dropout(p=dropout / 2),
        nn.Linear(512, num_classes),
    )
    return model


def load_model(checkpoint_path: Path = None, device: torch.device = None):
    """Load the trained model + class names from a checkpoint file."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = checkpoint_path or (MODELS_DIR / "best_model.pt")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {checkpoint_path}. Run `python src/train.py` first, "
            f"or `python run.py` to run the full pipeline."
        )

    ckpt = torch.load(checkpoint_path, map_location=device)
    class_names = ckpt["class_names"]
    dropout = ckpt.get("config", {}).get("dropout", 0.3)

    model = build_model_shell(len(class_names), dropout)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    return model, class_names, device


def predict_image(model, class_names, device, image_path: Path, top_k: int = 3):
    """Run inference on a single image. Returns list of (class_name, prob)."""
    pil_img = Image.open(image_path).convert("RGB")
    tensor = INFER_TRANSFORM(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), 1)[0]

    top_probs, top_idxs = torch.topk(probs, k=min(top_k, len(class_names)))
    return [(class_names[i], p.item()) for p, i in zip(top_probs, top_idxs)]


def predict_with_gradcam(model, class_names, device, image_path: Path, save_path: Path = None):
    """Run inference + Grad-CAM overlay for a single image. Saves overlay PNG."""
    import numpy as np

    pil_img = Image.open(image_path).convert("RGB")
    img_arr = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE)))
    tensor = INFER_TRANSFORM(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), 1)[0]
    pred_idx = probs.argmax().item()
    pred_class = class_names[pred_idx]
    confidence = probs[pred_idx].item()

    cam_engine = GradCAM(model, model.features[-1])
    cam, _ = cam_engine(tensor, class_idx=pred_idx)
    overlay = overlay_cam(img_arr, cam)

    save_path = save_path or (OUTPUTS_DIR / f"gradcam_{Path(image_path).stem}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(save_path)

    return pred_class, confidence, save_path


def main():
    parser = argparse.ArgumentParser(description="Predict plant disease from an image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--gradcam", action="store_true", help="Also save a Grad-CAM overlay.")
    args = parser.parse_args()

    model, class_names, device = load_model(args.checkpoint)

    results = predict_image(model, class_names, device, args.image, args.top_k)
    print(f"\nPredictions for {args.image}:")
    for cls, prob in results:
        print(f"  {cls:45s} {prob:.2%}")

    if args.gradcam:
        pred_class, confidence, save_path = predict_with_gradcam(
            model, class_names, device, args.image)
        print(f"\nGrad-CAM saved to: {save_path}")


if __name__ == "__main__":
    main()
