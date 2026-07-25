"""
gradcam.py
==========
Grad-CAM implementation for the EfficientNetB3 plant-disease model, ported
from the Colab notebook. Used by train.py (end-of-training visualisation),
predict.py (single-image explanation), and the FastAPI service.
"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

VIS_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class GradCAM:
    """Grad-CAM over a given target layer (typically the last conv block)."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self._grads = None
        self._acts = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "_acts", o.detach()))
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "_grads", go[0].detach()))

    def __call__(self, tensor: torch.Tensor, class_idx: int = None):
        self.model.eval()
        tensor = tensor.clone().requires_grad_(True)
        logits = self.model(tensor)
        if class_idx is None:
            class_idx = logits.argmax(1).item()
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self._grads.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def overlay_cam(img_arr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a Grad-CAM heatmap onto the original RGB image array."""
    h, w = img_arr.shape[:2]
    cam_r = cv2.resize(cam, (w, h))
    heat = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (alpha * heat + (1 - alpha) * img_arr).astype(np.uint8)


def explain_image(model, device, image_path: Path, class_names: list[str]):
    """
    Run Grad-CAM on a single image file. Returns:
      (original_arr, cam, overlay_arr, pred_class, confidence)
    """
    cam_engine = GradCAM(model, model.features[-1])

    pil_img = Image.open(image_path).convert("RGB")
    img_arr = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE)))
    tensor = VIS_TRANSFORM(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), 1)[0]
    pred_idx = probs.argmax().item()
    pred_class = class_names[pred_idx]
    confidence = probs[pred_idx].item()

    cam, _ = cam_engine(tensor, class_idx=pred_idx)
    overlay = overlay_cam(img_arr, cam)

    return img_arr, cam, overlay, pred_class, confidence


def generate_gradcam_grid(model, device, data_dir: Path, class_names: list[str],
                           outputs_dir: Path, n_samples: int = 6, seed: int = 99):
    """
    Recreates Colab Cell 11: picks n_samples random test images, runs
    Grad-CAM on each, and saves a grid figure to outputs_dir/gradcam_samples.png.
    """
    import matplotlib.pyplot as plt

    test_dir = data_dir / "test"
    test_classes = list(test_dir.iterdir())

    random.seed(seed)
    samples = []
    for _ in range(n_samples):
        cls_dir = random.choice(test_classes)
        imgs = list(cls_dir.iterdir())
        samples.append((random.choice(imgs), cls_dir.name))

    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    fig.suptitle("Grad-CAM — Input | Heatmap | Overlay", fontsize=13)

    for row, (img_path, true_class) in enumerate(samples):
        img_arr, cam, overlay, pred_class, confidence = explain_image(
            model, device, img_path, class_names)
        correct = "correct" if pred_class == true_class else "incorrect"

        axes[row, 0].imshow(img_arr)
        axes[row, 0].set_title(f"True: {true_class}", fontsize=7)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(cam, cmap="jet")
        axes[row, 1].set_title("Grad-CAM heatmap", fontsize=7)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(f"[{correct}] Pred: {pred_class} ({confidence:.1%})", fontsize=7)
        axes[row, 2].axis("off")

    plt.tight_layout()
    outputs_dir.mkdir(parents=True, exist_ok=True)
    save_path = outputs_dir / "gradcam_samples.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")
    return save_path
