import os
import shutil

# ----------------------------------------------------------
# Paths
# ----------------------------------------------------------
SOURCE_FOLDERS = [
    r"F:\NDAData\Baseline_Extracted",
    r"F:\NDAData\12M_Extracted",
    r"F:\NDAData\24M_Extracted",
    r"F:\NDAData\36M_Extracted",
    r"F:\NDAData\48M_Extracted",
    r"F:\NDAData\72M_Extracted",
    r"F:\NDAData\96M_Extracted",
]

DEST_ROOT = r"D:\Research UL Lafayette\From September 3, 2025\Prototype Learning\Code\Dataset_Classified"
PROG_DEST = os.path.join(DEST_ROOT, "progressor")
NONPROG_DEST = os.path.join(DEST_ROOT, "non_progressor")

os.makedirs(PROG_DEST, exist_ok=True)
os.makedirs(NONPROG_DEST, exist_ok=True)

# ----------------------------------------------------------
# Load filename lists
# ----------------------------------------------------------
def load_list(path):
    with open(path, "r") as f:
        return sorted(set([line.strip() for line in f if line.strip()]))

progressor_files = load_list("progressor_files.txt")
nonprog_files = load_list("non_progressor_files.txt")

# ----------------------------------------------------------
# Build a dictionary of all source files
# ----------------------------------------------------------
file_index = {}

for folder in SOURCE_FOLDERS:
    for fname in os.listdir(folder):
        if fname.endswith(".dcm"):
            file_index[fname] = os.path.join(folder, fname)

print(f"Indexed {len(file_index)} DICOM files.\n")

# ----------------------------------------------------------
# Helper to copy files
# ----------------------------------------------------------
def copy_files(file_list, destination):
    missing = []
    copied = 0
    for fname in file_list:
        if fname in file_index:
            shutil.copy(file_index[fname], os.path.join(destination, fname))
            copied += 1
        else:
            missing.append(fname)

    return copied, missing

# ----------------------------------------------------------
# Copy progressors
# ----------------------------------------------------------
prog_copied, prog_missing = copy_files(progressor_files, PROG_DEST)
print(f"Progressors: Copied {prog_copied}, Missing {len(prog_missing)}")

# ----------------------------------------------------------
# Copy non-progressors
# ----------------------------------------------------------
nonprog_copied, nonprog_missing = copy_files(nonprog_files, NONPROG_DEST)
print(f"Non-progressors: Copied {nonprog_copied}, Missing {len(nonprog_missing)}")

# ----------------------------------------------------------
# Save missing files for inspection
# ----------------------------------------------------------
with open("missing_progressors.txt", "w") as f:
    for m in prog_missing:
        f.write(m + "\n")

with open("missing_nonprogressors.txt", "w") as f:
    for m in nonprog_missing:
        f.write(m + "\n")

print("\nDONE.")
print("Missing lists saved as missing_progressors.txt and missing_nonprogressors.txt")
