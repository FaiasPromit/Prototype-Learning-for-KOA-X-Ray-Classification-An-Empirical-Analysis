import os
import argparse
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import vit_b_16
from tqdm import tqdm

from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef


# ============================================================
# ====================== DATASET ==============================
# ============================================================

class KOADataset(Dataset):
    def __init__(self, split, data_root, transform=None):
        self.transform = transform
        csv_path = os.path.join(data_root, split, "labels.csv")
        df = pd.read_csv(csv_path)

        self.image_paths = [
            os.path.join(data_root, split, "images", fname)
            for fname in df["filename"].tolist()
        ]
        self.labels = df["label"].astype(int).tolist()

        print(f"[{split}] Loaded {len(self.image_paths)} images.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("L")  # grayscale
        label = self.labels[idx]

        if self.transform:
            img = self.transform(img)

        return img, label


# ============================================================
# ==================== ViT-B/16 model ========================
# ============================================================

class ViTB16_128(nn.Module):
    """ViT-B/16 for grayscale + 128-d embedding."""
    def __init__(self):
        super().__init__()
        self.model = vit_b_16(weights=None)

        # Patch embedding (3->768) → (1->768)
        self.model.conv_proj = nn.Conv2d(
            1, self.model.conv_proj.out_channels,
            kernel_size=self.model.conv_proj.kernel_size,
            stride=self.model.conv_proj.stride,
            padding=self.model.conv_proj.padding,
            bias=False,
        )

        # Replace classifier head
        in_feats = self.model.heads.head.in_features
        self.model.heads.head = nn.Linear(in_feats, 128)

        # ViT requires fixed image size
        self.image_size = 224

    def forward(self, x):
        return self.model(x)


# ============================================================
# ====================== Prototype Loss =======================
# ============================================================

def prototype_loss_fn(embeddings, labels, p0, p1):
    d0 = torch.norm(embeddings - p0, dim=1)
    d1 = torch.norm(embeddings - p1, dim=1)
    return torch.mean(labels * d1 + (1 - labels) * d0)


# ============================================================
# ========================= Loaders ===========================
# ============================================================

def build_loaders(data_root, batch_size):

    tf = T.Compose([
        T.Resize((224, 224)),  # FIXED FOR ViT
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])

    train_ds = KOADataset("train", data_root, tf)
    val_ds   = KOADataset("val", data_root, tf)
    test_ds  = KOADataset("test", data_root, tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=8, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=8, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=8, pin_memory=True)

    return train_loader, val_loader, test_loader


# ============================================================
# ========================= Metrics ===========================
# ============================================================

def compute_metrics(model, loader, p0, p1, device):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            emb = model(imgs)
            d0 = torch.norm(emb - p0, dim=1)
            d1 = torch.norm(emb - p1, dim=1)
            preds = (d1 < d0).long()

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    acc = (torch.tensor(all_preds) == torch.tensor(all_labels)).float().mean().item()
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds)

    return acc, prec, rec, f1, mcc


# ============================================================
# ========================= Training ==========================
# ============================================================

def train_epoch(model, train_loader, p0, p1, optimizer, device):
    model.train()
    total_loss = 0

    for imgs, labels in tqdm(train_loader, desc="Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)

        emb = model(imgs)
        loss = prototype_loss_fn(emb, labels, p0, p1)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# ============================================================
# ============================ MAIN ===========================
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/ddnB/work/faias/KOA_Prototype_Learning/KOA_Final")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)  # smaller LR for ViT
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, test_loader = build_loaders(args.data_root, args.batch_size)

    model = ViTB16_128().to(device)

    p0 = torch.zeros(128, device=device, requires_grad=True)
    p1 = torch.zeros(128, device=device, requires_grad=True)

    optimizer = torch.optim.Adam(list(model.parameters()) + [p0, p1], lr=args.lr)

    # TRAIN LOOP
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, p0, p1, optimizer, device)
        acc, prec, rec, f1, mcc = compute_metrics(model, val_loader, p0, p1, device)

        print(
            f"Epoch {epoch:02d} | Loss={loss:.4f} | "
            f"Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | "
            f"F1={f1:.4f} | MCC={mcc:.4f}"
        )

    # FINAL TEST
    test_acc, test_prec, test_rec, test_f1, test_mcc = compute_metrics(model, test_loader, p0, p1, device)

    print("\n==============================")
    print("FINAL TEST METRICS (ViT-B/16):")
    print(f" Accuracy:  {test_acc:.4f}")
    print(f" Precision: {test_prec:.4f}")
    print(f" Recall:    {test_rec:.4f}")
    print(f" F1 Score:  {test_f1:.4f}")
    print(f" MCC:       {test_mcc:.4f}")
    print("==============================")

    torch.save({
        "model": model.state_dict(),
        "p0": p0.detach().cpu(),
        "p1": p1.detach().cpu()
    }, "koa_prototype_vit_b16.pt")

    print("Saved to koa_prototype_vit_b16.pt")


if __name__ == "__main__":
    main()
