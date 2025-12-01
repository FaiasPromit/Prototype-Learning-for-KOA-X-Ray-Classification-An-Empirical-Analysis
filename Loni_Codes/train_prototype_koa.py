import os
import argparse
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from tqdm import tqdm

from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef


# ============================================================
# ====================== DATASET ==============================
# ============================================================

class KOADataset(Dataset):
    def __init__(self, split, data_root, transform=None):
        """
        Expected folder structure:
            data_root/
                train/
                    images/
                    labels.csv
                val/
                    images/
                    labels.csv
                test/
                    images/
                    labels.csv
        """
        self.split = split
        self.data_root = data_root
        self.transform = transform

        csv_path = os.path.join(data_root, split, "labels.csv")
        df = pd.read_csv(csv_path)

        # CSV has: filename, patient_id, label
        self.image_paths = [
            os.path.join(data_root, split, "images", fname)
            for fname in df["filename"].tolist()
        ]

        self.labels = df["label"].astype(int).tolist()

        print(f"[{split}] Loaded {len(self.image_paths)} images.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        fp = self.image_paths[idx]
        label = self.labels[idx]

        img = Image.open(fp).convert("L")  # already CLAHE processed images

        if self.transform:
            img = self.transform(img)

        return img, label


# ============================================================
# ================== MODEL (FEATURE EXTRACTOR) ================
# ============================================================

class SimpleCNN(nn.Module):
    """Small CNN to extract 128-dim embeddings."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),

            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256)
        )

        # For 512×512 input, final feature map is 32×32
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, 128)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ============================================================
# ===================== PROTOTYPE LOSS ========================
# ============================================================

def prototype_loss_fn(embeddings, labels, p0, p1):
    """
    embeddings: B x 128
    labels:     B
    p0:         prototype for class 0
    p1:         prototype for class 1
    """

    d0 = torch.norm(embeddings - p0, dim=1)
    d1 = torch.norm(embeddings - p1, dim=1)

    # Correct class should be closer
    return torch.mean(
        labels * d1 + (1 - labels) * d0
    )


# ============================================================
# ===================== LOADER BUILDER ========================
# ============================================================

def build_loaders(data_root, batch_size):

    tf_train = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])

    tf_eval = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])

    train_ds = KOADataset("train", data_root, transform=tf_train)
    val_ds   = KOADataset("val", data_root, transform=tf_eval)
    test_ds  = KOADataset("test", data_root, transform=tf_eval)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    return train_loader, val_loader, test_loader


# ============================================================
# ======================= TRAINING ============================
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
# ====================== METRICS (NEW) ========================
# ============================================================

def compute_metrics(model, loader, p0, p1, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            emb = model(imgs)

            d0 = torch.norm(emb - p0, dim=1)
            d1 = torch.norm(emb - p1, dim=1)

            preds = (d1 < d0).long()

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = (torch.tensor(all_preds) == torch.tensor(all_labels)).float().mean().item()
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds)

    return accuracy, precision, recall, f1, mcc


# ============================================================
# ========================== MAIN =============================
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/ddnB/work/faias/KOA_Prototype_Learning/KOA_Final")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load data
    train_loader, val_loader, test_loader = build_loaders(args.data_root, args.batch_size)

    # Model + prototypes
    model = SimpleCNN().to(device)
    p0 = torch.zeros(128, device=device, requires_grad=True)
    p1 = torch.zeros(128, device=device, requires_grad=True)

    optimizer = torch.optim.Adam(list(model.parameters()) + [p0, p1], lr=args.lr)

    # Train
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, p0, p1, optimizer, device)

        acc, prec, rec, f1, mcc = compute_metrics(model, val_loader, p0, p1, device)

        print(
            f"Epoch {epoch:02d} | "
            f"Loss={loss:.4f} | "
            f"Acc={acc:.4f} | "
            f"Prec={prec:.4f} | "
            f"Rec={rec:.4f} | "
            f"F1={f1:.4f} | "
            f"MCC={mcc:.4f}"
        )

    # Final test
    test_acc, test_prec, test_rec, test_f1, test_mcc = compute_metrics(model, test_loader, p0, p1, device)

    print("\n==============================")
    print("FINAL TEST METRICS:")
    print(f" Accuracy:  {test_acc:.4f}")
    print(f" Precision: {test_prec:.4f}")
    print(f" Recall:    {test_rec:.4f}")
    print(f" F1 Score:  {test_f1:.4f}")
    print(f" MCC:       {test_mcc:.4f}")
    print("==============================")

    # Save prototypes + model
    torch.save({
        "model": model.state_dict(),
        "p0": p0.detach().cpu(),
        "p1": p1.detach().cpu()
    }, "koa_prototype_model.pt")

    print("Saved to koa_prototype_model.pt")


if __name__ == "__main__":
    main()


# import os
# import argparse
# import pandas as pd
# from PIL import Image
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms as T
# from tqdm import tqdm


# # ============================================================
# # ====================== DATASET ==============================
# # ============================================================

# class KOADataset(Dataset):
#     def __init__(self, split, data_root, transform=None):
#         """
#         Expected folder structure:
#             data_root/
#                 train/
#                     images/
#                     labels.csv
#                 val/
#                     images/
#                     labels.csv
#                 test/
#                     images/
#                     labels.csv
#         """
#         self.split = split
#         self.data_root = data_root
#         self.transform = transform

#         csv_path = os.path.join(data_root, split, "labels.csv")
#         df = pd.read_csv(csv_path)

#         # CSV has: filename, patient_id, label
#         self.image_paths = [
#             os.path.join(data_root, split, "images", fname)
#             for fname in df["filename"].tolist()
#         ]

#         self.labels = df["label"].astype(int).tolist()

#         print(f"[{split}] Loaded {len(self.image_paths)} images.")

#     def __len__(self):
#         return len(self.image_paths)

#     def __getitem__(self, idx):
#         fp = self.image_paths[idx]
#         label = self.labels[idx]

#         img = Image.open(fp).convert("L")  # already CLAHE processed images

#         if self.transform:
#             img = self.transform(img)

#         return img, label


# # ============================================================
# # ================== MODEL (FEATURE EXTRACTOR) ================
# # ============================================================

# class SimpleCNN(nn.Module):
#     """Small CNN to extract 128-dim embeddings."""

#     def __init__(self):
#         super().__init__()
#         self.features = nn.Sequential(
#             nn.Conv2d(1, 32, 3, stride=2, padding=1),
#             nn.ReLU(),
#             nn.BatchNorm2d(32),

#             nn.Conv2d(32, 64, 3, stride=2, padding=1),
#             nn.ReLU(),
#             nn.BatchNorm2d(64),

#             nn.Conv2d(64, 128, 3, stride=2, padding=1),
#             nn.ReLU(),
#             nn.BatchNorm2d(128),

#             nn.Conv2d(128, 256, 3, stride=2, padding=1),
#             nn.ReLU(),
#             nn.BatchNorm2d(256)
#         )

#         # For 512×512 input, final feature map is 32×32
#         self.pool = nn.AdaptiveAvgPool2d((1, 1))
#         self.fc = nn.Linear(256, 128)

#     def forward(self, x):
#         x = self.features(x)
#         x = self.pool(x)
#         x = x.view(x.size(0), -1)
#         return self.fc(x)


# # ============================================================
# # ===================== PROTOTYPE LOSS ========================
# # ============================================================

# def prototype_loss_fn(embeddings, labels, p0, p1):
#     """
#     embeddings: B x 128
#     labels:     B
#     p0:         prototype for class 0
#     p1:         prototype for class 1
#     """

#     d0 = torch.norm(embeddings - p0, dim=1)
#     d1 = torch.norm(embeddings - p1, dim=1)

#     # Correct class should be closer
#     return torch.mean(
#         labels * d1 + (1 - labels) * d0
#     )


# # ============================================================
# # ===================== LOADER BUILDER ========================
# # ============================================================

# def build_loaders(data_root, batch_size):

#     tf_train = T.Compose([
#         T.Resize((512, 512)),
#         T.ToTensor(),
#         T.Normalize([0.5], [0.5])
#     ])

#     tf_eval = T.Compose([
#         T.Resize((512, 512)),
#         T.ToTensor(),
#         T.Normalize([0.5], [0.5])
#     ])

#     train_ds = KOADataset("train", data_root, transform=tf_train)
#     val_ds   = KOADataset("val", data_root, transform=tf_eval)
#     test_ds  = KOADataset("test", data_root, transform=tf_eval)

#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
#     val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
#     test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

#     return train_loader, val_loader, test_loader


# # ============================================================
# # ======================= TRAINING ============================
# # ============================================================

# def train_epoch(model, train_loader, p0, p1, optimizer, device):
#     model.train()
#     total_loss = 0

#     for imgs, labels in tqdm(train_loader, desc="Train", leave=False):
#         imgs, labels = imgs.to(device), labels.to(device)

#         emb = model(imgs)
#         loss = prototype_loss_fn(emb, labels, p0, p1)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#     return total_loss / len(train_loader)


# # ============================================================
# # ====================== VALIDATION ===========================
# # ============================================================

# def compute_accuracy(model, loader, p0, p1, device):
#     model.eval()
#     correct = 0
#     total = 0

#     with torch.no_grad():
#         for imgs, labels in loader:
#             imgs, labels = imgs.to(device), labels.to(device)
#             emb = model(imgs)

#             d0 = torch.norm(emb - p0, dim=1)
#             d1 = torch.norm(emb - p1, dim=1)

#             preds = (d1 < d0).long()
#             correct += (preds == labels).sum().item()
#             total += len(labels)

#     return correct / total


# # ============================================================
# # ========================== MAIN =============================
# # ============================================================

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--data_root", type=str, default="/ddnB/work/faias/KOA_Prototype_Learning/KOA_Final")
#     parser.add_argument("--batch_size", type=int, default=32)
#     parser.add_argument("--epochs", type=int, default=20)
#     parser.add_argument("--lr", type=float, default=1e-3)
#     args = parser.parse_args()

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print("Using device:", device)

#     # Load data
#     train_loader, val_loader, test_loader = build_loaders(args.data_root, args.batch_size)

#     # Model + prototypes
#     model = SimpleCNN().to(device)
#     p0 = torch.zeros(128, device=device, requires_grad=True)
#     p1 = torch.zeros(128, device=device, requires_grad=True)

#     optimizer = torch.optim.Adam(list(model.parameters()) + [p0, p1], lr=args.lr)

#     # Train
#     for epoch in range(1, args.epochs + 1):
#         loss = train_epoch(model, train_loader, p0, p1, optimizer, device)
#         acc = compute_accuracy(model, val_loader, p0, p1, device)

#         print(f"Epoch {epoch:02d} | Loss={loss:.4f} | Val Acc={acc:.4f}")

#     # Final test
#     test_acc = compute_accuracy(model, test_loader, p0, p1, device)
#     print("\n==============================")
#     print("FINAL TEST ACCURACY:", test_acc)
#     print("==============================")

#     # Save prototypes + model
#     torch.save({
#         "model": model.state_dict(),
#         "p0": p0.detach().cpu(),
#         "p1": p1.detach().cpu()
#     }, "koa_prototype_model.pt")

#     print("Saved to koa_prototype_model.pt")


# if __name__ == "__main__":
#     main()
