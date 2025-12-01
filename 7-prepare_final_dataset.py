import os
import cv2
import csv
import random
import shutil
from collections import defaultdict

# ============================================
# CONFIG
# ============================================

base = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\Dataset_Classified"

nonprog_dir = os.path.join(base, "non_progressor_cropped")
prog_dir = os.path.join(base, "progressor_cropped")

output_base = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\KOA_Final"

splits = ["train", "val", "test"]
ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

IMG_SIZE = 512  # final image size

# ============================================
# CLAHE setup
# ============================================

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

def apply_clahe(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    enhanced = clahe.apply(gray)
    resized = cv2.resize(enhanced, (IMG_SIZE, IMG_SIZE))
    return resized

# ============================================
# Extract patient ID (first 10 or 8 digits pattern)
# ============================================

def extract_patient_id(fname):
    digits = "".join([c for c in fname if c.isdigit()])
    return digits[:10] if len(digits) >= 10 else digits

# ============================================
# Load dataset
# ============================================

all_data = []

def load_dir(folder, label):
    files = [f for f in os.listdir(folder) if f.lower().endswith((".png",".jpg",".jpeg"))]
    for f in files:
        pid = extract_patient_id(f)
        all_data.append((pid, f, label, os.path.join(folder, f)))

load_dir(nonprog_dir, 0)
load_dir(prog_dir, 1)

print(f"Loaded {len(all_data)} total images.")

# ============================================
# Group by patient
# ============================================

patient_groups = defaultdict(list)
for pid, fname, label, path in all_data:
    patient_groups[pid].append((fname, label, path))

patient_ids = list(patient_groups.keys())
random.shuffle(patient_ids)

# ============================================
# Split patient-wise
# ============================================

num_patients = len(patient_ids)
train_end = int(num_patients * ratios["train"])
val_end = train_end + int(num_patients * ratios["val"])

train_pids = set(patient_ids[:train_end])
val_pids = set(patient_ids[train_end:val_end])
test_pids = set(patient_ids[val_end:])

# ============================================
# Create output folders
# ============================================

for split in splits:
    os.makedirs(os.path.join(output_base, split, "images"), exist_ok=True)

# ============================================
# Write CSV files
# ============================================

csv_files = {
    split: open(os.path.join(output_base, split, "labels.csv"), "w", newline="")
    for split in splits
}

csv_writers = {split: csv.writer(csv_files[split]) for split in splits}

for split in splits:
    csv_writers[split].writerow(["filename", "patient_id", "label"])

# ============================================
# Save images split-wise
# ============================================

def assign_split(pid):
    if pid in train_pids: return "train"
    if pid in val_pids: return "val"
    return "test"

for pid, fname, label, path in all_data:
    split = assign_split(pid)

    # Preprocess image
    img = cv2.imread(path)
    processed = apply_clahe(img)

    # Save final image
    out_path = os.path.join(output_base, split, "images", fname)
    cv2.imwrite(out_path, processed)

    # Write row
    csv_writers[split].writerow([fname, pid, label])

# Close CSVs
for f in csv_files.values():
    f.close()

print("\n==========================================")
print("DONE! Final KOA dataset created at:")
print(output_base)
print("==========================================")
