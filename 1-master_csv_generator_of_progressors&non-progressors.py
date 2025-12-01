import os
import pandas as pd
import numpy as np
from glob import glob

# =========================================================
# 1. Load all KL files
# =========================================================
KL_PATH = r"F:\NDAData\KL_Grades"
files = glob(os.path.join(KL_PATH, "kxr_sq_bu*.txt"))

dfs = {
    os.path.basename(f).split(".")[0]:
    pd.read_csv(f, sep="|", engine="python")
    for f in files
}

# =========================================================
# 2. Detect KL and BARCDBU columns automatically
# =========================================================
kl_cols = {}
barc_cols = {}

for name, df in dfs.items():
    kl_cols[name] = [c for c in df.columns if "KL" in c.upper()][0]
    barc_cols[name] = [c for c in df.columns if "BARC" in c.upper()][0]

# =========================================================
# 3. Baseline table (BU00 only)
# =========================================================
bu00 = dfs["kxr_sq_bu00"][["ID", "SIDE",
                           kl_cols["kxr_sq_bu00"],
                           barc_cols["kxr_sq_bu00"]]]

bu00 = bu00.rename(columns={
    kl_cols["kxr_sq_bu00"]: "Baseline_KL",
    barc_cols["kxr_sq_bu00"]: "BARCDBU_BU00"
})

# Create KneeID
bu00["KneeID"] = bu00["ID"].astype(str) + "_" + bu00["SIDE"].astype(str)

# =========================================================
# 4. Merge follow-up KL and BARCDBU columns
# =========================================================
follow_list = ["kxr_sq_bu01", "kxr_sq_bu03", "kxr_sq_bu05",
               "kxr_sq_bu06", "kxr_sq_bu08", "kxr_sq_bu10"]

master = bu00.copy()

for name in follow_list:
    df = dfs[name][["ID", "SIDE", kl_cols[name], barc_cols[name]]]
    df = df.rename(columns={
        kl_cols[name]: f"KL_{name.upper()}",
        barc_cols[name]: f"BARCDBU_{name.upper()}"
    })
    master = master.merge(df, on=["ID", "SIDE"], how="left")

# =========================================================
# 5. FILTER: Keep ONLY baseline KL = 0 or 1
# =========================================================
master = master[master["Baseline_KL"].isin([0, 1])].copy()

# =========================================================
# 6. Compute earliest & maximum follow-up KL
# =========================================================
follow_kl_cols = [f"KL_{n.upper()}" for n in follow_list]

def earliest_follow(row):
    for col in follow_kl_cols:
        if not pd.isna(row[col]):
            return row[col]
    return np.nan

def max_follow(row):
    vals = [row[c] for c in follow_kl_cols if not pd.isna(row[c])]
    return max(vals) if len(vals) else np.nan

master["Followup_KL_First"] = master.apply(earliest_follow, axis=1)
master["Followup_KL_Max"] = master.apply(max_follow, axis=1)

# =========================================================
# 7. Apply YOUR progression rule
#
# Rule:
#   Progressor       = any follow-up KL >= 2
#   Non-progressor   = all follow-up KL <= 1
#   No follow        = no follow-up KL exists
#
# =========================================================
def classify(row):
    flist = [row[c] for c in follow_kl_cols if not pd.isna(row[c])]
    if len(flist) == 0:
        return "no_follow"

    if any(f >= 2 for f in flist):
        return "progressor"

    if all(f <= 1 for f in flist):
        return "non_progressor"

    return "other"   # should rarely happen

master["Progression_Label"] = master.apply(classify, axis=1)

# =========================================================
# 8. Save final output
# =========================================================
out_path = os.path.join(KL_PATH, "master_kl_progression.csv")
master.to_csv(out_path, index=False)

print("Master spreadsheet saved to:")
print(out_path)
