"""

STAGE B

Load Z from Stage A
Low-Mid-High running quantile discretization
FP-Growth for synchronous patterns (frequent sensors)
SPADE for temporally sequential patterns (if x comes first, y comes after a certain amount of time)
ILP with Aleph induction logic rules
Save output for Stage C

--------------------------------------------------------------------------------
"""

import os
import re
import pickle
import random
import warnings
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------
# PATHS
# --------------------------------------------------------------------------------

OUT_DIR     = Path(r"C:\Users\Aless\PycharmProjects\Demo1\OUTPUT")
Z_PATH      = OUT_DIR / "Z_train.pkl"
META_PATH   = OUT_DIR / "meta.pkl"
X_PHYS_PATH = OUT_DIR / "X_normalized.pkl"

CSPADE_TMP = Path(r"C:\Users\Aless\PycharmProjects\Demo1\cspade_tmp")
CSPADE_TMP.mkdir(parents=True, exist_ok=True)

for var in ("TMPDIR", "TMP", "TEMP"):
    os.environ[var] = str(CSPADE_TMP)
os.chdir(CSPADE_TMP)

# --------------------------------------------------------------------------------
# PARAMETERS
# --------------------------------------------------------------------------------

KEEP_IDX          = list(range(16))
FP_MIN_SUPPORT    = 0.30
FP_MIN_CONFIDENCE = 0.85
SPADE_SUPPORT     = 0.20
SPADE_MIN_COUNT   = 500
SPADE_WINDOW      = 5   #how many items in window
SPADE_STRIDE      = 3   #how many steps forward (ALWAYS > SPADE_WINDOW)
DISC_WINDOW       = 50
TARGET_SENSOR     = 1
H_HORIZON         = 3


# Physical target feature of X_normalized to define positives
# columns X_normalized: 0-3 current, 4-7 voltage, 8-11 temperature, 12-15 resistance, 16-19 charge_cap, 20-23 discharge_cap
# each group: mean(0), min(1), max(2), last(3)


TARGET_PHYS_COL = 20
DROP_THRESHOLD  = 0.12  # minimum relative drop to be considered positive (12%) #MODIFY WITH CAUTION

ALEPH_MAX_TIMESTEPS = 400   #DO NOT RAISE TOO MUCH
ALEPH_NEG_RATIO     = 2
MAX_SPADE_IN_MODEB  = 10    #DO NOT RAISE TOO MUCH

# --------------------------------------------------------------------------------
# LOAD OUTPUT STAGE A
# --------------------------------------------------------------------------------


with open(Z_PATH, "rb") as f:
    Z = np.asarray(pickle.load(f), dtype=np.float32)

with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

with open(X_PHYS_PATH, "rb") as f:
    X_phys = np.asarray(pickle.load(f), dtype=np.float32)

print(f"X_phys shape: {X_phys.shape}  (original features of the battery)")
print(f"TARGET_PHYS_COL={TARGET_PHYS_COL}  DROP_THRESHOLD={DROP_THRESHOLD}")
print(f"Z shape: {Z.shape}  (unique values: {np.unique(Z)})")

# --------------------------------------------------------------------------------
# DISCRETIZATION RUNNING QUANTILES
# --------------------------------------------------------------------------------

def discretize_series_running(series, window=50):
    series = pd.Series(series)
    q33 = series.rolling(window, min_periods=5).quantile(0.33)
    q66 = series.rolling(window, min_periods=5).quantile(0.66)
    labels = []
    for i in range(len(series)):
        v = series.iloc[i]
        if np.isnan(q33.iloc[i]) or np.isnan(q66.iloc[i]):
            labels.append("MID")
            continue
        if v <= q33.iloc[i]:
            labels.append("LOW")
        elif v <= q66.iloc[i]:
            labels.append("MID")
        else:
            labels.append("HIGH")
    return pd.Series(labels)

matrix = Z
discrete_matrix = np.array(
    [discretize_series_running(matrix[:, i], window=DISC_WINDOW)
     for i in range(matrix.shape[1])]
).T
discrete_matrix = np.where(discrete_matrix == 'nan', 'vuoto', discrete_matrix)
discrete_matrix = discrete_matrix[:2000]

print(f"discrete_matrix shape: {discrete_matrix.shape}")

# --------------------------------------------------------------------------------
# FP-GROWTH
# --------------------------------------------------------------------------------

print("FP-Growth synchronous patterns")

item = [
    [f"S{j+1}={row[j]}" for j in KEEP_IDX if row[j] != 'void']
    for row in discrete_matrix
]
te     = TransactionEncoder()
onehot = te.fit(item).transform(item)
df_fp  = pd.DataFrame(onehot, columns=te.columns_)

freq     = fpgrowth(df_fp, min_support=FP_MIN_SUPPORT, use_colnames=True, max_len=3)    #min support modifiable up
rules_fp = association_rules(freq, metric="confidence", min_threshold=FP_MIN_CONFIDENCE)    #min confidence modifiable up

sensor_freq = {}
for itemset in freq["itemsets"]:    #every item returned by fpgrowth
    for item_str in itemset:    #every item in itemset
        m = re.match(r"S(\d+)=", item_str)  #m if item is SX=
        if m:
            s = int(m.group(1)) - 1 #correction py index
            sensor_freq[s] = sensor_freq.get(s, 0) + 1  #counts number of sensor frequencies

KEEP_IDX = sorted(sensor_freq, key=lambda x: -sensor_freq[x])[:18]  #keeps 18 most frequent sensors DO NOT RAISE TOO MUCH
print(f"frequent itemsets: {len(freq)}  |  Selected sensors: {KEEP_IDX}")

# --------------------------------------------------------------------------------
# SPADE
# --------------------------------------------------------------------------------

print("SPADE sequential patterns")


from pycspade.helpers import spade, print_result

transactions = [
    [f"S{j+1}{val}" for j, val in enumerate(row) if j in KEEP_IDX]  #creates S1=HIGH where j is column
    for row in discrete_matrix
]

#transforms S1=HIGH in 1 for SPADE
vocab   = {}
next_id = 1
for itemset in transactions:
    for it in itemset:
        if it not in vocab:
            vocab[it] = next_id
            next_id  += 1
invvocab = {v: k for k, v in vocab.items()} #reverse

input_path = CSPADE_TMP / "cspade_input.txt"
with open(input_path, "w", encoding="utf-8") as f:
    for seqid, start in enumerate(
        range(0, len(transactions) - SPADE_WINDOW + 1, SPADE_STRIDE), start=1   #spade window and stride modifiable up
    ):
        window = transactions[start:start + SPADE_WINDOW]
        eid = 1
        for itemset in window:  #every itemset in window (timestamp)
            ids = sorted({vocab[it] for it in itemset if it in vocab})  #item to number
            if not ids:
                continue
            f.write(f"{seqid} {eid} {len(ids)} " + " ".join(map(str, ids)) + "\n")  #spade format on f
            eid += 1

result = spade(filename=input_path.as_posix(), support=SPADE_SUPPORT, parse=True)

def decode_step(step_ids, invvocab):    #for reading spade results we reconstruct items while keeping the connection
    decoded = []
    for iid in step_ids:
        raw = str(invvocab.get(iid, ""))
        m = re.match(r"S(\d+)(LOW|MID|HIGH)", raw)
        if m:
            decoded.append((m.group(2).lower(), int(m.group(1))))
    return decoded  #ex S1=HIGH ----> ("high", 1)

spade_structured = []
minedobjects = result.get("mined_objects", [])

for obj in minedobjects:    #all patterns by SPADE
    s = str(obj)
    if " - " not in s:  #failsafe
        continue
    pat, sup = s.split(" - ")
    nums = re.findall(r"\d+", sup)
    if not nums or int(nums[0]) < SPADE_MIN_COUNT:  #count must be <
        continue
    groups = re.findall(r"\((.*?)\)", pat)
    steps  = []
    for g in groups:        #finds groups creates patterns
        toks = re.split(r"[,\s]+", g.strip())
        ids  = [int(t) for t in toks if t.isdigit()]
        if ids:
            steps.append(ids)
    if len(steps) >= 2 and len(spade_structured) < 100: #must be >2 and first 100 DO NOT INCREASE
        spade_structured.append(steps)

print(f"Pattern SPADE extracted: {len(spade_structured)}")

# --------------------------------------------------------------------------------
# ILP — ALEPH
# --------------------------------------------------------------------------------

print(f"\n# --------------------------------------------------------------------------------")

print("ILP rule induction")


ALEPH_DIR = OUT_DIR / "ALEPH"
ALEPH_DIR.mkdir(parents=True, exist_ok=True)

#various aleph requirements
def write_aleph_files(discrete_matrix, keep_idx, out_dir,
                      spade_structured, invvocab,
                      X_phys=None,
                      target_phys_col=20,
                      drop_threshold=0.10,
                      target_sensor=1, H=3,
                      max_timesteps=300,
                      neg_ratio=3,
                      max_spade_in_modeb=10):

    lab_map = {"LOW": "low", "MID": "mid", "HIGH": "high"}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    indices = np.linspace(0, len(discrete_matrix) - 1, max_timesteps, dtype=int)
    dm = discrete_matrix[indices]
    T2, _ = dm.shape
    print(f"Aleph works on {T2} timestep (of {len(discrete_matrix)} total)")

    bg_lines = []

#aleph variables
    bg_lines += [
        ":- use_module(library(aleph)).",
        ":- aleph.",
        ":- aleph_set(nodes,8000).",                #number of nodes in the search tree, can be raised but not too much in respect to other values
        ":- aleph_set(search,heuristic).",          #type of search DO NOT CHANGE
        ":- aleph_set(minpos,3).",                  #minimum of positive examples
        ":- aleph_set(noise,2).",                   #maximum of negative examples
        ":- aleph_set(clauselength,6).",            #maximum literals sx of the rule, DO NOT RAISE OVER 8, SLOWS DOWN TOO MUCH
        "",
    ]

#variuous rules structures
    for t in range(1, T2):
        bg_lines.append(f"next({t},{t+1}).")
    bg_lines.append("")

    for t in range(T2):
        for h in range(1, H + 1):
            if t + h < T2:
                bg_lines.append(f"within_h({t+1},{t+h+1}).")
    bg_lines.append("")

    for t in range(T2):
        for j in keep_idx:
            val = str(dm[t, j])
            if val in lab_map:
                bg_lines.append(f"{lab_map[val]}(s{j+1},{t+1}).")
    bg_lines.append("")

    pattern_names = []
    for idx, pattern in enumerate(spade_structured):
        pname = f"pattern_{idx}"
        pattern_names.append(pname)
        body_atoms = []
        Lp = len(pattern)
        time_vars = [f"T{i}" for i in range(Lp - 1)] + ["T"]
        for i in range(Lp - 1):
            body_atoms.append(f"next({time_vars[i]},{time_vars[i+1]})")
        for step_i, step in enumerate(pattern):
            decoded = decode_step(step, invvocab)
            for (val, sensor) in decoded:
                body_atoms.append(f"{val}(s{sensor},{time_vars[step_i]})")
        bg_lines.append(f"{pname}(T) :- " + ", ".join(body_atoms) + ".")
    bg_lines.append("")

    #various construction for the rules TO MODIFY RULE STRUCTURE CHANGE HERE, DETERMINATION E MODEB
    bg_lines.append(":- modeh(*,future_val(+int)).")
    bg_lines.append("")
    bg_lines.append(":- modeb(*,within_h(+int,-int)).")
    for j in keep_idx:
        bg_lines.append(f":- modeb(*,high(s{j+1},+int)).")
        bg_lines.append(f":- modeb(*,mid(s{j+1},+int)).")
        bg_lines.append(f":- modeb(*,low(s{j+1},+int)).")
    bg_lines.append("")
    for pname in pattern_names[:max_spade_in_modeb]:
        bg_lines.append(f":- modeb(*,{pname}(+int)).")
    bg_lines.append("")

    bg_lines.append(":- determination(future_val/1,within_h/2).")
    bg_lines.append(":- determination(future_val/1,high/2).")
    bg_lines.append(":- determination(future_val/1,mid/2).")
    bg_lines.append(":- determination(future_val/1,low/2).")
    for pname in pattern_names[:max_spade_in_modeb]:
        bg_lines.append(f":- determination(future_val/1,{pname}/1).")
    bg_lines.append("")

    (out_dir / "bg.b").write_text("\n".join(bg_lines), encoding="utf-8")

    # Positive examples: drop physical feature whiting H steps
    positives = set()
    if X_phys is not None:
        X_phys_trim = X_phys[indices]
        col = target_phys_col
        col_range = X_phys[:, col].max() - X_phys[:, col].min()
        abs_threshold = drop_threshold * col_range
        print(f"physical target: col {col}  range [{X_phys_trim[:,col].min():.3f}, {X_phys_trim[:,col].max():.3f}]")
        print(f"col_range={col_range:.3f}  abs_threshold={abs_threshold:.4f}")
        for t in range(T2 - H):
            val_now = X_phys_trim[t, col]
            for k in range(1, H + 1):
                if t + k >= len(X_phys_trim):
                    break
                val_future = X_phys_trim[t + k, col]
                if val_now > val_future and (val_now - val_future) >= abs_threshold:
                    positives.add(t + 1)
                    break
    else:
        sensor_idx = target_sensor - 1
        for t in range(T2 - H):
            if dm[t, sensor_idx] != "HIGH":
                continue
            for k in range(1, H + 1):
                if dm[t+k, sensor_idx] in ["MID", "LOW"]:
                    positives.add(t + 1)
                    break

    all_times      = set(range(1, T2 - H + 1))
    candidate_negs = sorted(all_times - positives)
    max_neg        = max(len(positives) * neg_ratio, 50)
    if len(candidate_negs) > max_neg:
        neg_times = sorted(random.sample(candidate_negs, max_neg))
    else:
        neg_times = candidate_negs

    print(f"Positive examples: {len(positives)}  negative: {len(neg_times)}")
    if len(positives) < 3:
        print(" less than 3 positives, Aleph won't find anything. lower DROP_THRESHOLD.")
    if len(positives) > T2 * 0.3:
        print(" positive examples >30%, bug in the drop calculation.")

    pos_lines = [":- begin_in_pos."] + [f"future_val({t})." for t in sorted(positives)] + [":- end_in_pos."]
    neg_lines = [":- begin_in_neg."] + [f"future_val({t})." for t in neg_times] + [":- end_in_neg."]

    (out_dir / "pos.f").write_text("\n".join(pos_lines), encoding="utf-8")
    (out_dir / "neg.n").write_text("\n".join(neg_lines), encoding="utf-8")

    return out_dir


aleph_dir = write_aleph_files(
    discrete_matrix, KEEP_IDX, ALEPH_DIR,
    spade_structured, invvocab,
    X_phys=X_phys,
    target_phys_col=TARGET_PHYS_COL,
    drop_threshold=DROP_THRESHOLD,
    target_sensor=TARGET_SENSOR,
    H=H_HORIZON,
    max_timesteps=ALEPH_MAX_TIMESTEPS,
    neg_ratio=ALEPH_NEG_RATIO,
    max_spade_in_modeb=MAX_SPADE_IN_MODEB,
)

# Aleph via WSL
aleph_wsl    = str(aleph_dir).replace("C:\\", "/mnt/c/").replace("\\", "/")
cmd          = ["wsl", "bash", "-c", f"cd {aleph_wsl} && swipl exp.pl"]
result_aleph = subprocess.run(cmd, capture_output=True, text=True)
aleph_output = result_aleph.stdout

print(result_aleph.stdout)

# --------------------------------------------------------------------------------
# SAVE DATA
# --------------------------------------------------------------------------------

with open(OUT_DIR / "spade_structured.pkl", "wb") as f:
    pickle.dump(spade_structured, f)

with open(OUT_DIR / "invvocab.pkl", "wb") as f:
    pickle.dump(invvocab, f)

with open(OUT_DIR / "discrete_matrix.pkl", "wb") as f:
    pickle.dump(discrete_matrix, f)

with open(OUT_DIR / "keep_idx.pkl", "wb") as f:
    pickle.dump(KEEP_IDX, f)

with open(OUT_DIR / "aleph_output.txt", "w", encoding="utf-8") as f:
    f.write(aleph_output)


print(f"spade_structured.pkl  — {len(spade_structured)} pattern")
print(f"invvocab.pkl          — {len(invvocab)} voci")
print(f"discrete_matrix.pkl   — shape {discrete_matrix.shape}")
print(f"keep_idx.pkl          — {KEEP_IDX}")
print(f"aleph_output.txt      — output Aleph")


