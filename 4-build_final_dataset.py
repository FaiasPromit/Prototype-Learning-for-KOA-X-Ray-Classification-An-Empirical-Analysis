import os
import pydicom
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

# ============================================================
# PATHS
# ============================================================
MASTER_CSV = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\master_kl_progression.csv"

SOURCE_FOLDERS = [
    r"F:\NDAData\Baseline_Extracted",
    r"F:\NDAData\12M_Extracted",
    r"F:\NDAData\24M_Extracted",
    r"F:\NDAData\36M_Extracted",
    r"F:\NDAData\48M_Extracted",
    r"F:\NDAData\72M_Extracted",
    r"F:\NDAData\96M_Extracted",
]

OUT_PROG = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\Dataset_Classified\progressor_knee_only"
OUT_NONPROG = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\Dataset_Classified\non_progressor_knee_only"

os.makedirs(OUT_PROG, exist_ok=True)
os.makedirs(OUT_NONPROG, exist_ok=True)

# ============================================================
# LOAD MASTER CSV
# ============================================================
df = pd.read_csv(MASTER_CSV)

# ============================================================
# FILENAME BUILDER
# ============================================================
def to_filename(barc):
    if pd.isna(barc):
        return None
    last8 = str(int(barc))[-8:]
    return f"{last8.zfill(8)}.tar_1.dcm"

# ============================================================
# CROP KNEE BASED ON SIDE
# ============================================================
def crop_knee(img, side):
    h, w = img.shape
    mid = w // 2
    if side == 2:      # LEFT knee
        return img[:, :mid]
    else:              # RIGHT knee
        return img[:, mid:]

# ============================================================
# NORMALIZE IMAGE
# ============================================================
def normalize(img):
    img = img.astype(np.float32)
    img -= img.min()
    img /= (img.max() + 1e-8)
    img *= 255
    return img.astype(np.uint8)

# ============================================================
# BUILD FILE INDEX FOR FAST LOOKUP
# ============================================================
file_index = {}

for folder in SOURCE_FOLDERS:
    for f in os.listdir(folder):
        if f.lower().endswith(".dcm"):
            file_index[f] = os.path.join(folder, f)

print(f"Indexed {len(file_index)} DICOM files.\n")

# ============================================================
# MAIN PROCESSING LOOP
# ============================================================
metadata = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    subject_id = row["ID"]
    side = row["SIDE"]
    label = row["Progression_Label"]

    # ------------------------------------------------------
    # Determine which BARCDBU to use
    # ------------------------------------------------------
    if label == "non_progressor":
        selected_bu = "BU00"
        selected_barc = row["BARCDBU_BU00"]

    else:  # PROGRESSOR
        bu_order = ["BU01", "BU03", "BU05", "BU06", "BU08", "BU10"]
        selected_bu = None
        selected_barc = None

        for bu in bu_order:
            kl_col = f"KL_{bu}"
            barc_col = f"BARCDBU_{bu}"

            # fallback: alternative naming
            if kl_col not in df.columns:
                kl_col = f"KL_KXR_SQ_{bu}"
            if barc_col not in df.columns:
                barc_col = f"BARCDBU_KXR_SQ_{bu}"

            if kl_col not in row or pd.isna(row[kl_col]):
                continue

            kl_val = row[kl_col]

            if kl_val <= 1:
                selected_bu = bu
                selected_barc = row[barc_col]

            if kl_val >= 2:
                break

    # Convert to actual filename
    filename = to_filename(selected_barc)
    if filename is None:
        continue

    # ------------------------------------------------------
    # Locate the DICOM file
    # ------------------------------------------------------
    if filename not in file_index:
        continue

    dicom_path = file_index[filename]

    # ------------------------------------------------------
    # Load the DICOM
    # ------------------------------------------------------
    try:
        ds = pydicom.dcmread(dicom_path)
        img = ds.pixel_array
    except:
        continue

    # ------------------------------------------------------
    # Crop knee
    # ------------------------------------------------------
    knee_img = crop_knee(img, side)

    # ------------------------------------------------------
    # Normalize intensity
    # ------------------------------------------------------
    knee_img = normalize(knee_img)

    # ------------------------------------------------------
    # Save output PNG
    # ------------------------------------------------------
    out_name = filename.replace(".dcm", f"_knee.png")

    if label == "progressor":
        out_path = os.path.join(OUT_PROG, out_name)
    else:
        out_path = os.path.join(OUT_NONPROG, out_name)

    Image.fromarray(knee_img).save(out_path)

    # ------------------------------------------------------
    # Store metadata
    # ------------------------------------------------------
    metadata.append({
        "filename": out_name,
        "subject_id": subject_id,
        "side": side,
        "label": label,
        "source_BU": selected_bu,
        "BARCDBU": selected_barc,
        "baseline_KL": row.get("KL_BU00", None),
        "final_KL": row.get("FinalKL", None)
    })

# ============================================================
# SAVE FINAL METADATA CSV
# ============================================================
final_df = pd.DataFrame(metadata)
final_df.to_csv("final_training_metadata.csv", index=False)

print("\nDONE!")
print("Knee images saved to:")
print(" -", OUT_PROG)
print(" -", OUT_NONPROG)
print("Metadata saved as final_training_metadata.csv")
