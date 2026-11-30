
from pathlib import Path
import yaml
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet34, ResNet34_Weights
import torchvision.transforms.functional as TF


ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "data.yaml", encoding="utf-8"))

SIZE = CFG["training"]["image_size"]
BATCH = CFG["training"]["batch_size"]
EPOCHS = CFG["training"]["epochs"]
LR = CFG["training"]["learning_rate"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

SEED = CFG["training"]["seed"]
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# --------------------------------------------------
# DATASET
# --------------------------------------------------

class DefectDataset(Dataset):
    def __init__(self, image_dir, mask_dir, size):
        self.image_dir = ROOT / CFG["dataset_root"] / image_dir
        self.mask_dir = ROOT / CFG["dataset_root"] / mask_dir
        self.size = size

        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        self.images = sorted(
            p for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

        if not self.images:
            raise RuntimeError(f"No images found in {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.mask_dir / image_path.name

        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask: {mask_path}")

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = TF.resize(image, [self.size, self.size])
        mask = TF.resize(
            mask, [self.size, self.size],
            interpolation=TF.InterpolationMode.NEAREST
        )

        image = TF.to_tensor(image)
        image = TF.normalize(
            image,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        mask = TF.to_tensor(mask)
        mask = (mask > 0).float()

        return image, mask


# --------------------------------------------------
# RESNET34 U-NET
# --------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ResNet34UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)

        self.encoder0 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu
        )
        self.pool = backbone.maxpool
        self.encoder1 = backbone.layer1
        self.encoder2 = backbone.layer2
        self.encoder3 = backbone.layer3
        self.encoder4 = backbone.layer4

        self.center = ConvBlock(512, 256)

        self.up4 = ConvBlock(256 + 256, 128)
        self.up3 = ConvBlock(128 + 128, 64)
        self.up2 = ConvBlock(64 + 64, 32)
        self.up1 = ConvBlock(32 + 64, 32)

        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]

        e0 = self.encoder0(x)        # 64 channels, 1/2 size
        e1 = self.encoder1(self.pool(e0))  # 64 channels
        e2 = self.encoder2(e1)        # 128 channels
        e3 = self.encoder3(e2)        # 256 channels
        e4 = self.encoder4(e3)        # 512 channels

        c = self.center(e4)

        x = nn.functional.interpolate(
            c, size=e3.shape[2:], mode="bilinear", align_corners=False
        )
        x = self.up4(torch.cat([x, e3], dim=1))

        x = nn.functional.interpolate(
            x, size=e2.shape[2:], mode="bilinear", align_corners=False
        )
        x = self.up3(torch.cat([x, e2], dim=1))

        x = nn.functional.interpolate(
            x, size=e1.shape[2:], mode="bilinear", align_corners=False
        )
        x = self.up2(torch.cat([x, e1], dim=1))

        x = nn.functional.interpolate(
            x, size=e0.shape[2:], mode="bilinear", align_corners=False
        )
        x = self.up1(torch.cat([x, e0], dim=1))

        x = nn.functional.interpolate(
            x, size=input_size, mode="bilinear", align_corners=False
        )

        return self.final(x)


# --------------------------------------------------
# LOSS
# --------------------------------------------------

class DiceLoss(nn.Module):
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        smooth = 1.0

        intersection = (probs * targets).sum(dim=(1, 2, 3))
        denominator = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))

        dice = (2 * intersection + smooth) / (denominator + smooth)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets) + self.dice(logits, targets)


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0

    for images, masks in loader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, masks)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def main():
    train_dataset = DefectDataset(
        CFG["train_images"], CFG["train_masks"], SIZE
    )
    val_dataset = DefectDataset(
        CFG["val_images"], CFG["val_masks"], SIZE
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH, shuffle=True,
        num_workers=CFG["training"]["num_workers"]
    )

    val_loader = DataLoader(
        val_dataset, batch_size=BATCH, shuffle=False,
        num_workers=CFG["training"]["num_workers"]
    )

    model = ResNet34UNet(
        pretrained=CFG["model"]["pretrained"]
    ).to(DEVICE)

    criterion = CombinedLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    output_dir = ROOT / CFG["output_dir"]
    checkpoint_dir = ROOT / CFG["checkpoint_dir"]

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience = 10
    no_improve = 0

    history = []

    print(f"Device: {DEVICE}")
    print(f"Train images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")

    for epoch in range(EPOCHS):
        train_loss = run_epoch(model, train_loader, criterion, optimizer)
        val_loss = run_epoch(model, val_loader, criterion)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0

            torch.save(
                model.state_dict(),
                checkpoint_dir / "best_model.pth"
            )
            print("Best model saved.")
        else:
            no_improve += 1

        if no_improve >= patience:
            print("Early stopping triggered.")
            break

    # Save training history
    with open(output_dir / "training_history.csv", "w") as f:
        f.write("epoch,train_loss,val_loss\n")
        for row in history:
            f.write(
                f"{row['epoch']},{row['train_loss']},{row['val_loss']}\n"
            )

    # Plot losses
    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot([x["epoch"] for x in history],
             [x["train_loss"] for x in history], label="Train Loss")
    plt.plot([x["epoch"] for x in history],
             [x["val_loss"] for x in history], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ResNet34 U-Net Training")
    plt.legend()
    plt.grid(True)

    plt.savefig(output_dir / "training_curves.png", dpi=200)
    plt.close()

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
