"""

STAGE A

Loading battery cycles (MATR dataset) (train + test, separated)
Extraction of 24 features per cycle (6 signals out of 4 statistics)
Min-max normalization calculated ONLY on the train and applied to both
Sliding window
16×16 grid spatialization
Binary dCNN evolution (vectorized with 2D convolution)
Pseudoinverse decoding
Save Z_train Z_test meta X_normalized


--------------------------------------------------------------------------------
"""

import random
import pickle
import re
import numpy as np
import matplotlib.pyplot as plt
import glob
from pathlib import Path
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn.functional as F

SEED = 1984
random.seed(SEED)
np.random.seed(SEED)

# --------------------------------------------------------------------------------
# PATHS
# --------------------------------------------------------------------------------

DATA_DIR = Path(r"F:\path\to\save\processed\data")
OUT_DIR  = Path(r"C:\Users\Aless\PycharmProjects\Demo1\OUTPUT")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# follows official split MATR Primary (MATRPrimaryTestTrainTestSplitter)
# from: BatteryML/train_test_split/matr_split.py
TRAIN_IDS = [
    'b1c1',  'b1c3',  'b1c5',  'b1c7',  'b1c11', 'b1c15',
    'b1c17', 'b1c19', 'b1c21', 'b1c24', 'b1c26', 'b1c28',
    'b1c30', 'b1c32', 'b1c34', 'b1c36', 'b1c38', 'b1c40',
    'b1c42', 'b1c44', 'b2c0',  'b2c2',  'b2c4',  'b2c6',
    'b2c11', 'b2c13', 'b2c17', 'b2c19', 'b2c21', 'b2c23',
    'b2c25', 'b2c27', 'b2c29', 'b2c31', 'b2c33', 'b2c35',
    'b2c37', 'b2c39', 'b2c41', 'b2c43', 'b2c45'
]
TEST_IDS = [
    'b1c0',  'b1c2',  'b1c4',  'b1c6',  'b1c9',  'b1c14',
    'b1c16', 'b1c18', 'b1c20', 'b1c23', 'b1c25', 'b1c27',
    'b1c29', 'b1c31', 'b1c33', 'b1c35', 'b1c37', 'b1c39',
    'b1c41', 'b1c43', 'b1c45', 'b2c3',  'b2c5',  'b2c10',
    'b2c12', 'b2c14', 'b2c18', 'b2c20', 'b2c22', 'b2c24',
    'b2c26', 'b2c28', 'b2c30', 'b2c32', 'b2c34', 'b2c36',
    'b2c38', 'b2c40', 'b2c42', 'b2c44', 'b2c46'
    # b2c1 excluded as per the paper (outlier), perhaps exclude others? I don't know
]

# --------------------------------------------------------------------------------
# PARAMETERS
# --------------------------------------------------------------------------------

L        = 8
STRIDE   = 1
H        = 16
W        = 16
K_STEPS  = 4

# LIMIT NUMBER OF CELLS TO SPEED UP, IF NONE=ALL
MAX_CELLS_TRAIN = 4
MAX_CELLS_TEST  = 4

A_AE = np.array([
    [ 0.5,  1.0,  0.5],
    [ 1.0, -3.0,  1.0],
    [ 0.5,  1.0,  0.5]
], dtype=np.float32)

B_AE = np.array([
    [0.0, 0.2, 0.0],
    [0.2, 1.0, 0.2],
    [0.0, 0.2, 0.0]
], dtype=np.float32)

Z_BIAS_AE = -0.1

# --------------------------------------------------------------------------------
# FEATURE KEYS
# --------------------------------------------------------------------------------

BASE_KEYS = [
    "current_in_A",
    "voltage_in_V",
    "temperature_in_C",
    "internal_resistance_in_ohm",
    "charge_capacity_in_Ah",
    "discharge_capacity_in_Ah",
]

def summarize(v):
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    a = a[np.isfinite(a)]
    return [float(np.mean(a)), float(np.min(a)), float(np.max(a)), float(a[-1])]

# --------------------------------------------------------------------------------
# LOAD CYCLES
# --------------------------------------------------------------------------------


def load_cycles(files):
    cycles = []
    for file in files:
        with open(file, "rb") as f:
            bd = pickle.load(f)
            cycles.extend(bd["cycle_data"])
    return cycles

train_files = [DATA_DIR / f"MATR_{cid}.pkl" for cid in TRAIN_IDS
               if (DATA_DIR / f"MATR_{cid}.pkl").exists()]
if MAX_CELLS_TRAIN: train_files = train_files[:MAX_CELLS_TRAIN]

test_files  = [DATA_DIR / f"MATR_{cid}.pkl" for cid in TEST_IDS
               if (DATA_DIR / f"MATR_{cid}.pkl").exists()]
if MAX_CELLS_TEST:  test_files  = test_files[:MAX_CELLS_TEST]


print(f"Train files: {len(train_files)} cells")
for f in train_files:
    print(f"  {Path(f).name}")
print(f"Test files:  {len(test_files)} cells")
for f in test_files:
    print(f"  {Path(f).name}")

cycles_train = load_cycles(train_files)
cycles_test  = load_cycles(test_files)
print(f"\nTrain cycles: {len(cycles_train)}  |  Test Cycles: {len(cycles_test)}")

# --------------------------------------------------------------------------------
# EXTRACTION OF 24 FEATURES
# --------------------------------------------------------------------------------

def extract_features(cycles):
    X_rows = []
    for c in cycles:
        row = []
        for k in BASE_KEYS:
            if k in c and c[k] is not None:
                row.extend(summarize(c[k]))
        X_rows.append(row)
    return np.asarray(X_rows, dtype=np.float32)

X_train_raw = extract_features(cycles_train)
X_test_raw  = extract_features(cycles_test)
print(f"\nX_train_raw: {X_train_raw.shape}  X_test_raw: {X_test_raw.shape}")

# --------------------------------------------------------------------------------
# NORMALIZATION of min/max calculated ONLY on train (applied on test)
# --------------------------------------------------------------------------------

X_min = X_train_raw.min(axis=0, keepdims=True)
X_max = X_train_raw.max(axis=0, keepdims=True)

X_train = (X_train_raw - X_min) / (X_max - X_min + 1e-8)
X_test  = (X_test_raw  - X_min) / (X_max - X_min + 1e-8)

X_train = X_train.astype(np.float32)
X_test  = X_test.astype(np.float32)

T_train, C = X_train.shape
T_test,  _ = X_test.shape
print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")

# --------------------------------------------------------------------------------
# SLIDING WINDOW
# --------------------------------------------------------------------------------

def make_windows(x_tc, L, stride):
    T, C = x_tc.shape
    n = (T - L) // stride + 1
    return np.stack([x_tc[i*stride:i*stride+L, :] for i in range(n)], axis=0)

Xw_train = make_windows(X_train, L=L, stride=STRIDE)
Xw_test  = make_windows(X_test,  L=L, stride=STRIDE)
print(f"Xw_train: {Xw_train.shape}  Xw_test: {Xw_test.shape}")

# --------------------------------------------------------------------------------
# SPATIALIZATION creates grid 16×16
# --------------------------------------------------------------------------------

def spatialize(window_lc, H, W):
    flat   = window_lc.reshape(-1)  #flattens in 1D vector
    target = H * W      #target shape
    if flat.size < target:  #if less then target repeats until target
        reps  = int(np.ceil(target / flat.size))
        flat2 = np.tile(flat, reps)[:target]
    else:
        flat2 = flat[:target]
    return flat2.reshape(H, W).astype(np.float32)   #tranforms and converts to float

grids_train = np.stack([spatialize(Xw_train[i], H, W) for i in range(len(Xw_train))], axis=0)   #train and test
grids_test  = np.stack([spatialize(Xw_test[i],  H, W) for i in range(len(Xw_test))],  axis=0)

# --------------------------------------------------------------------------------
# EVOLUTION dCNN BINARY  vectorized with convolution 2d
# --------------------------------------------------------------------------------

# torch kernel
_kernel_A = torch.tensor(A_AE).unsqueeze(0).unsqueeze(0)  # converts original arrays in pytorch (1,1,3,3)
_kernel_B = torch.tensor(B_AE).unsqueeze(0).unsqueeze(0)


#evolution binary dcnn
def compute_Z(grids):       #binary fingerprint

    N = len(grids)
    u = torch.tensor(grids, dtype=torch.float32)  # (N,16,16)

    # normalize every grid in [0,1]
    g_min = u.flatten(1).min(1).values[:, None, None]
    g_max = u.flatten(1).max(1).values[:, None, None]
    u = (u - g_min) / (g_max - g_min + 1e-8)

    # initial binary state
    u_mean = u.flatten(1).mean(1)[:, None, None]
    x = torch.where(u >= u_mean, torch.ones_like(u), -torch.ones_like(u))

    # Conv2d --------> needs (N,C,H,W)
    u_ = u.unsqueeze(1)   # (N,1,16,16)

    for _ in range(K_STEPS):    #repeats evolution for K steps 4 arbit
        x_ = x.unsqueeze(1) #channel dimensions
        feedback    = F.conv2d(x_, _kernel_A, padding=1).squeeze(1) #applies kernel A to x
        feedforward = F.conv2d(u_, _kernel_B, padding=1).squeeze(1) #applies kernel B to x
        total = feedback + feedforward + Z_BIAS_AE  #sum
        s = torch.sign(total)   #applies cutoff
        x = torch.where(s != 0, s, torch.ones_like(s))  #swaps 0 to have binary values

    return x.reshape(N, -1).numpy()



Z_train = compute_Z(grids_train)
print(f"Z_train: {Z_train.shape}  unique values: {np.unique(Z_train)}")

Z_test  = compute_Z(grids_test)
print(f"Z_test:  {Z_test.shape}   unique values: {np.unique(Z_test)}")

# --------------------------------------------------------------------------------
# ONE-SHOT DECODING (moore pseudoinverse)  //ONLY ON TRAIN//
# --------------------------------------------------------------------------------

N_train = Z_train.shape[0] #Z train = dcnn output, binary fingerprint
Y_train = Xw_train.reshape(N_train, -1).astype(np.float32)  #original data
Z1_train = np.concatenate([Z_train, np.ones((N_train, 1), dtype=np.float32)], axis=1)   #adding bias
W_dec    = np.linalg.pinv(Z1_train) @ Y_train   #calculate pseudoinverse Z to Y

# train reconstruction
Y_hat_train  = Z1_train @ W_dec
Xw_hat_train = Y_hat_train.reshape(N_train, L, C)   #original LxC

# test reconstruction
N_test   = Z_test.shape[0]
Z1_test  = np.concatenate([Z_test, np.ones((N_test, 1), dtype=np.float32)], axis=1)
Y_hat_test   = Z1_test @ W_dec  #applies decoder created on train
Xw_hat_test  = Y_hat_test.reshape(N_test, L, C)

# --------------------------------------------------------------------------------
# REBUILD SIGNAL unifying all reconstructions
# --------------------------------------------------------------------------------

def overlap_add_weighted(Xw_hat, T, L, stride):
    N2, L2, C2 = Xw_hat.shape   #n,dimensions,features
    w    = 1.0 - np.abs(np.linspace(-1, 1, L2)).astype(np.float32)  #gives more weight to borders, to mitigate errors or padding
    w   /= (w.sum() + 1e-8) #bias
    X_hat = np.zeros((T, C2), dtype=np.float32)
    wsum  = np.zeros((T, 1),  dtype=np.float32)

    for i in range(N2): #all windows
        s = i * stride  #start
        e = s + L2  #end
        X_hat[s:e] += Xw_hat[i] * w[:, None]    #adds window
        wsum[s:e]  += w[:, None]    #adds weights
    return X_hat / (wsum + 1e-8)    #divides by total weight

X_hat_train = overlap_add_weighted(Xw_hat_train, T=T_train, L=L, stride=STRIDE) #all train
X_hat_test  = overlap_add_weighted(Xw_hat_test,  T=T_test,  L=L, stride=STRIDE) #all test


mse_train = np.mean((X_train - X_hat_train) ** 2)
mse_test  = np.mean((X_test  - X_hat_test)  ** 2)
print(f"\nMSE reconstruction train: {mse_train:.6f}")
print(f"MSE reconstruction test:  {mse_test:.6f}")

# --------------------------------------------------------------------------------
# VISUALIZATION
# --------------------------------------------------------------------------------

feat_idx = 20
fig, axes = plt.subplots(2, 1, figsize=(10, 7))
axes[0].plot(X_train[:, feat_idx], label="Original train", linewidth=2)
axes[0].plot(X_hat_train[:, feat_idx], label="Reconstructed", linewidth=2, alpha=0.8)
axes[0].set_title("Stage A — Reconstruction TRAIN feature 20" )
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(X_test[:, feat_idx], label="Original test (b2)", linewidth=2, color="green")
axes[1].plot(X_hat_test[:, feat_idx], label="Reconstructed", linewidth=2, alpha=0.8, color="orange")
axes[1].set_title("Stage A — Reconstruction TEST feature 20")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(str(OUT_DIR / "stage_a_reconstruction.png"), dpi=120)
plt.show()

# --------------------------------------------------------------------------------
# SAVE DATA
# --------------------------------------------------------------------------------

with open(OUT_DIR / "Z_train.pkl", "wb") as f:
    pickle.dump(Z_train, f)

with open(OUT_DIR / "Z_test.pkl", "wb") as f:
    pickle.dump(Z_test, f)

# Z.pkl = Z_train for compatibility with Stage B that uses Z.pkl
with open(OUT_DIR / "Z.pkl", "wb") as f:
    pickle.dump(Z_train, f)

with open(OUT_DIR / "X_normalized.pkl", "wb") as f:
    pickle.dump(X_train, f)

with open(OUT_DIR / "X_normalized_test.pkl", "wb") as f:
    pickle.dump(X_test, f)

meta = {
    "N_train":  int(N_train),
    "N_test":   int(N_test),
    "D":        int(Z_train.shape[1]),
    "H":        int(H),
    "W":        int(W),
    "L":        int(L),
    "stride":   int(STRIDE),
    "K_steps":  int(K_STEPS),
    "T_train":  int(T_train),
    "T_test":   int(T_test),
    "C_feat":   int(C),
    "X_min":    X_min,
    "X_max":    X_max,
}
with open(OUT_DIR / "meta.pkl", "wb") as f:
    pickle.dump(meta, f)

print(f"Z_train.pkl          shape={Z_train.shape}  (binary {{-1,+1}})")
print(f"Z_test.pkl           shape={Z_test.shape}   (binary {{-1,+1}})")
print(f"Z.pkl                shape={Z_train.shape}  (= Z_train, for stage B)")
print(f"X_normalized.pkl     shape={X_train.shape}")
print(f"X_normalized_test.pkl shape={X_test.shape}")
print(f"meta.pkl             N_train={N_train}  N_test={N_test}")

