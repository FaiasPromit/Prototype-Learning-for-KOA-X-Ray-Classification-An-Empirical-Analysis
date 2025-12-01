import pandas as pd

MASTER_CSV = r"F:\NDAData\KL_Grades\master_kl_progression.csv"

df = pd.read_csv(MASTER_CSV)

# ------------------------------
# Helper: Convert BARCDBU → filename
# ------------------------------
def to_filename(barc):
    if pd.isna(barc):
        return None
    last8 = str(int(barc))[-8:]
    return f"{last8.zfill(8)}.tar_1.dcm"

# ------------------------------
# Storage
# ------------------------------
progressor_files = []
non_progressor_files = []

# ------------------------------
# BUILD LISTS
# ------------------------------
for _, row in df.iterrows():

    label = row["Progression_Label"]

    # =============================
    # NON-PROGRESSOR → baseline only
    # =============================
    if label == "non_progressor":
        barc = row.get("BARCDBU_BU00")
        fname = to_filename(barc)
        if fname:
            non_progressor_files.append(fname)
        continue

    # =============================
    # PROGRESSOR → last KL<=1 before KL>=2
    # =============================
    if label == "progressor":

        # Follow-up BUxx columns in order
        bu_list = ["BU01", "BU03", "BU05", "BU06", "BU08", "BU10"]

        target_barcode = None

        for bu in bu_list:
            kl_col = f"KL_kxr_sq_{bu.lower()}"
            barc_col = f"BARCDBU_kxr_sq_{bu.lower()}"

            # Handle uppercase/lowercase flexible matching
            kl_matches = [c for c in df.columns if c.lower() == kl_col.lower()]
            barc_matches = [c for c in df.columns if c.lower() == barc_col.lower()]

            if not kl_matches or not barc_matches:
                continue

            kl_val = row[kl_matches[0]]

            if pd.isna(kl_val):
                continue

            if kl_val <= 1:
                target_barcode = row[barc_matches[0]]

            if kl_val >= 2:
                break

        if target_barcode:
            fname = to_filename(target_barcode)
            if fname:
                progressor_files.append(fname)

# ------------------------------
# SAVE OUTPUT FILES
# ------------------------------
with open("progressor_files.txt", "w") as f:
    for x in progressor_files:
        f.write(x + "\n")

with open("non_progressor_files.txt", "w") as f:
    for x in non_progressor_files:
        f.write(x + "\n")

print("Generated:")
print(" - progressor_files.txt")
print(" - non_progressor_files.txt")
