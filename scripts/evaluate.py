
from pathlib import Path
import json
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader

from train import DefectDataset, ResNet34UNet


ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "data.yaml", encoding="utf-8"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = CFG["training"]["image_size"]
THRESHOLD = 0.5


def main():
    test_dataset = DefectDataset(
        CFG["test_images"], CFG["test_masks"], SIZE
    )

    loader = DataLoader(
        test_dataset,
        batch_size=CFG["training"]["batch_size"],
        shuffle=False,
        num_workers=0
    )

    model = ResNet34UNet(pretrained=False).to(DEVICE)

    checkpoint_path = ROOT / CFG["checkpoint_dir"] / "best_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")

    model.load_state_dict(
        torch.load(checkpoint_path, map_location=DEVICE)
    )

    model.eval()

    tp = fp = fn = tn = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)
            predictions = (torch.sigmoid(logits) > THRESHOLD).float()

            tp += ((predictions == 1) & (masks == 1)).sum().item()
            fp += ((predictions == 1) & (masks == 0)).sum().item()
            fn += ((predictions == 0) & (masks == 1)).sum().item()
            tn += ((predictions == 0) & (masks == 0)).sum().item()

    epsilon = 1e-7

    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)
    dice = (2 * tp) / (2 * tp + fp + fn + epsilon)
    iou = tp / (tp + fp + fn + epsilon)
    pixel_accuracy = (tp + tn) / (tp + tn + fp + fn + epsilon)

    metrics = {
        "pixel_precision": precision,
        "pixel_recall": recall,
        "dice_coefficient": dice,
        "iou": iou,
        "pixel_accuracy": pixel_accuracy,
        "threshold": THRESHOLD,
        "device": DEVICE
    }

    result_dir = ROOT / CFG["output_dir"]
    result_dir.mkdir(exist_ok=True)

    with open(result_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nTEST EVALUATION")
    print("-" * 40)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print(f"\nSaved metrics: {result_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
