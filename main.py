# Multi-model Semantic Segmentation Training Pipeline
# Models: UNet, SegNet, Attention UNet, DeepLabV3+, PSPNet, FCN

import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 20
BATCH_SIZE = 4
LR = 1e-4

# -------------------------------------------------
# Example Dataset (Replace with Kaggle dataset class)
# -------------------------------------------------
class DummyDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 100

    def __getitem__(self, idx):
        img = torch.randn(3,256,256)
        mask = torch.randint(0,2,(1,256,256)).float()
        return img, mask

train_loader = DataLoader(DummyDataset(), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(DummyDataset(), batch_size=BATCH_SIZE)

# -------------------------------------------------
# Metrics
# -------------------------------------------------
def dice_score(pred, target, eps=1e-7):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum()
    return (2*inter + eps)/(pred.sum()+target.sum()+eps)

# -------------------------------------------------
# Model Factory
# -------------------------------------------------
def get_models():
    models = {
        "UNet": smp.Unet("resnet34", encoder_weights="imagenet", classes=1),
        "SegNet": smp.FPN("resnet34", encoder_weights="imagenet", classes=1),
        "AttentionUNet": smp.Unet("resnet34", encoder_weights="imagenet", decoder_attention_type="scse", classes=1),
        "DeepLabV3+": smp.DeepLabV3Plus("resnet34", encoder_weights="imagenet", classes=1),
        "PSPNet": smp.PSPNet("resnet34", encoder_weights="imagenet", classes=1),
        "FCN": smp.FPN("resnet50", encoder_weights="imagenet", classes=1),
    }
    return models

# -------------------------------------------------
# Training Loop
# -------------------------------------------------
def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total_loss = 0
    for x,y in loader:
        x,y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out,y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss/len(loader)


def validate(model, loader):
    model.eval()
    d = 0
    with torch.no_grad():
        for x,y in loader:
            x,y = x.to(DEVICE), y.to(DEVICE)
            out = torch.sigmoid(model(x))
            d += dice_score(out,y).item()
    return d/len(loader)

# -------------------------------------------------
# Main Experiment Runner
# -------------------------------------------------
def run_experiments():
    results = []
    models = get_models()

    for name, model in models.items():
        print(f"Training {name}")
        model = model.to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.BCEWithLogitsLoss()

        for epoch in range(EPOCHS):
            train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
            val_dice = validate(model, val_loader)
            print(f"{name} Epoch {epoch+1}: loss={train_loss:.4f} dice={val_dice:.4f}")

        results.append({"Model": name, "Dice": val_dice})

    df = pd.DataFrame(results)
    df.to_csv("model_results.csv", index=False)
    print(df)


if __name__ == "__main__":
    run_experiments()
