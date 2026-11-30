
from pathlib import Path
import argparse

import yaml
import torch
import numpy as np
from PIL import Image

import torchvision.transforms.functional as TF

from train import ResNet34UNet


ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "data.yaml", encoding="utf-8"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = CFG["training"]["image_size"]
THRESHOLD = 0.5


def preprocess(image):
    resized = image.resize((SIZE, SIZE))
    tensor = TF.to_tensor(resized)
    tensor = TF.normalize(
        tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    return tensor.unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Image or folder path")
    parser.add_argument("--output", default="results/predictions")
    args = parser.parse_args()

    source = Path(args.source)
    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = ROOT / CFG["checkpoint_dir"] / "best_model.pth"

    if not source.exists():
        raise FileNotFoundError(f"Input not found: {source}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")

    model = ResNet34UNet(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.eval()

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    if source.is_file():
        image_paths = [source]
    else:
        image_paths = sorted(
            p for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        )

    if not image_paths:
        raise RuntimeError("No supported images found.")

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        original_size = image.size

        input_tensor = preprocess(image).to(DEVICE)

        with torch.no_grad():
            probability = torch.sigmoid(model(input_tensor))[0, 0]

        mask = (probability > THRESHOLD).cpu().numpy().astype(np.uint8) * 255

        mask_image = Image.fromarray(mask).resize(
            original_size, Image.Resampling.NEAREST
        )

        mask_path = output_dir / f"{image_path.stem}_mask.png"
        mask_image.save(mask_path)

        # Overlay predicted defect region in red
        original = np.array(image).astype(np.float32)
        mask_full = np.array(mask_image) > 0

        overlay = original.copy()
        overlay[mask_full] = (
            0.5 * original[mask_full] + 0.5 * np.array([255, 0, 0])
        )

        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        overlay_path = output_dir / f"{image_path.stem}_overlay.jpg"
        Image.fromarray(overlay).save(overlay_path)

        print(f"Processed: {image_path.name}")
        print(f"Mask: {mask_path}")
        print(f"Overlay: {overlay_path}")

    print("\nPrediction completed.")


if __name__ == "__main__":
    main()
