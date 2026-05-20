"""

econdo dCNN  (template diversi da Stage A)
Design matrix X dai reservoir states binari
85% confidence filter sulle regole Aleph
SAT sanity filter  rimuove regole subsunte
penalty matrix R dalle regole filtrate
closed-form formula W = (X'X + λR)^-1 X'y
ASP zero-violation check via clingo
Inference edge-device

"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import re
import pickle
import subprocess
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path

# --------------------------------------------------------------------------------
# COSTANTI (per dCNN)
# --------------------------------------------------------------------------------

H_GRID          = 16
W_GRID          = 16
K_STEPS         = 4
L               = 8
STRIDE          = 1
LAMBDA          = 0.12
HORIZON         = 3
TARGET_PHYS_COL = 20
CONFIDENCE_THR  = 0.60

OUT_DIR = Path(r"C:\Users\Aless\PycharmProjects\Demo1\OUTPUT")

# Template Stage C — diversi da Stage A
A_C = np.array([
    [ 0.3,  0.6,  0.3],
    [ 0.6, -2.4,  0.6],
    [ 0.3,  0.6,  0.3]
], dtype=np.float32)

B_C = np.array([
    [0.1, 0.1, 0.1],
    [0.1, 2.0, 0.1],
    [0.1, 0.1, 0.1]
], dtype=np.float32)

Z_BIAS_C = +0.1

_kernel_A_C = torch.tensor(A_C).unsqueeze(0).unsqueeze(0)
_kernel_B_C = torch.tensor(B_C).unsqueeze(0).unsqueeze(0)

# --------------------------------------------------------------------------------
# SECONDO dCNN
# --------------------------------------------------------------------------------

#Singola finestra usata per inferenza futura
def evolve_reservoir_C(g0_float: np.ndarray, K_steps: int) -> np.ndarray:
    u = torch.tensor(g0_float, dtype=torch.float32).unsqueeze(0)
    g_min, g_max = u.min(), u.max()
    u = (u - g_min) / (g_max - g_min + 1e-8)
    x = torch.where(u >= u.mean(), torch.ones_like(u), -torch.ones_like(u))
    u_ = u.unsqueeze(0)
    for _ in range(K_steps):
        x_ = x.unsqueeze(0)
        feedback    = F.conv2d(x_, _kernel_A_C, padding=1).squeeze(0)
        feedforward = F.conv2d(u_, _kernel_B_C, padding=1).squeeze(0)
        total = feedback + feedforward + Z_BIAS_C
        s = torch.sign(total)
        x = torch.where(s != 0, s, torch.ones_like(s))
    return x.squeeze(0).numpy().astype(np.float32)


def build_design_matrix(Z: np.ndarray) -> tuple:
    N, D = Z.shape
    u = torch.tensor(Z.reshape(N, H_GRID, W_GRID), dtype=torch.float32)
    g_min = u.flatten(1).min(1).values[:, None, None]
    g_max = u.flatten(1).max(1).values[:, None, None]
    u = (u - g_min) / (g_max - g_min + 1e-8)
    x = torch.where(u >= u.flatten(1).mean(1)[:, None, None],
                    torch.ones_like(u), -torch.ones_like(u))
    u_ = u.unsqueeze(1)
    for _ in range(K_STEPS):
        x_ = x.unsqueeze(1)
        feedback    = F.conv2d(x_, _kernel_A_C, padding=1).squeeze(1)
        feedforward = F.conv2d(u_, _kernel_B_C, padding=1).squeeze(1)
        total = feedback + feedforward + Z_BIAS_C
        s = torch.sign(total)
        x = torch.where(s != 0, s, torch.ones_like(s))
    reservoir_states = x.reshape(N, -1).numpy().astype(np.float32)
    print(f"Reservoir C valori unici: {np.unique(reservoir_states)}  ← deve essere [-1. 1.]")
    X_design = np.concatenate(
        [reservoir_states, np.ones((N, 1), dtype=np.float32)], axis=1
    )
    return X_design, reservoir_states


# --------------------------------------------------------------------------------
# DISCRETIZZAZIONE (replica Stage B per costruire discrete_matrix_test)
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


def build_discrete_matrix(Z: np.ndarray, disc_window: int = 50) -> np.ndarray:
    dm = np.array(
        [discretize_series_running(Z[:, i], window=disc_window)
         for i in range(Z.shape[1])]
    ).T
    dm = np.where(dm == 'nan', 'vuoto', dm)
    return dm


# --------------------------------------------------------------------------------
# 2. PARSING REGOLE ALEPH
# --------------------------------------------------------------------------------

#estrae regole uniche
def parse_aleph_rules(rules_text: str) -> list:
    theory_blocks = list(re.finditer(r'\[theory\](.*?)(?=\[Training set|\Z)',
                                     rules_text, re.DOTALL))
    if not theory_blocks:
        print("WARN Nessun blocco theory trovato")
        return []
    theory_text = theory_blocks[-1].group(1)
    print(f"Blocco theory ({len(theory_text)} chars)")

    parsed = []
    seen   = set()
    for match in re.finditer(r"future_val\(\w+\)\s*:-\s*(.+?)\.", theory_text, re.DOTALL):
        body_str = match.group(1).strip().replace("\n", " ")
        if body_str in seen:
            continue
        seen.add(body_str)
        rule = {"body_str": body_str, "body_patterns": [], "body_atoms": []}
        for pid in re.findall(r"pattern_(\d+)", body_str):
            rule["body_patterns"].append(int(pid))
        for pred, sensor, var in re.findall(r"(high|mid|low)\(s(\d+),(\w+)\)", body_str):
            rule["body_atoms"].append({"pred": pred, "sensor": int(sensor), "var": var})
        for va, vb in re.findall(r"within_h\((\w+),(\w+)\)", body_str):
            rule["body_atoms"].append({"pred": "within_h", "var_from": va, "var_to": vb})
        if rule["body_patterns"] or rule["body_atoms"]:
            parsed.append(rule)
            print(f"Regola: {body_str}")
    return parsed


# --------------------------------------------------------------------------------
# CONFIDENCE FILTER 85%
#    Paper: "We keep rules that clear an 85% confidence bar on held-out data" ------> NON RISPETTATO, SPIEGATO PERCHE' SU PAPER
# --------------------------------------------------------------------------------

def filter_rules_confidence(rules, discrete_matrix, X_phys,
                            target_phys_col, drop_threshold, H, threshold=0.85):
    N = discrete_matrix.shape[0]

    positives_held = set()
    for t in range(N - H):
        val_now = X_phys[t, target_phys_col]
        for k in range(1, H + 1):
            if t + k >= len(X_phys):
                break
            if (val_now - X_phys[t + k, target_phys_col]) / (val_now + 1e-8) >= drop_threshold:
                positives_held.add(t)
                break

    kept = []
    for rule in rules:
        pos_hit = neg_hit = 0
        for i in range(N - H):
            start = i * STRIDE
            end = start + L
            if end > N:
                continue
            win = discrete_matrix[start:end]
            if _rule_active(rule, win, H):
                if i in positives_held:
                    pos_hit += 1
                else:
                    neg_hit += 1
        total = pos_hit + neg_hit
        conf = pos_hit / total if total > 0 else 0.0
        status = "OK" if conf >= threshold else "NOT OK"
        print(f" {status} conf={conf:.2f}  {rule['body_str'][:70]}")
        if conf >= threshold:
            rule["confidence"] = conf
            kept.append(rule)

    print(f"Regole post-filtro: {len(kept)}/{len(rules)}")
    return kept


# --------------------------------------------------------------------------------
# SANITY FILTER
# --------------------------------------------------------------------------------

def sat_sanity_filter(rules: list) -> list:

#Rimuove regole subsunte tipo se body(A) sottoinsieme body(B) e conf(A) >= conf(B) allora B è più specifica ma meno generale quindi rimuove B.

    if not rules:
        return rules

    def get_atoms(rule):
        atoms = set()
        for atom in rule["body_atoms"]:
            if atom["pred"] in ("high", "mid", "low"):
                atoms.add(f"{atom['pred']}(s{atom['sensor']},{atom['var']})")
            elif atom["pred"] == "within_h":
                atoms.add(f"within_h({atom['var_from']},{atom['var_to']})")
        for pid in rule["body_patterns"]:
            atoms.add(f"pattern_{pid}")
        return atoms

    filtered = []
    for i, rule_i in enumerate(rules):
        atoms_i = get_atoms(rule_i)
        subsumed = False
        for j, rule_j in enumerate(rules):
            if i == j:
                continue
            atoms_j = get_atoms(rule_j)
            if atoms_j < atoms_i:
                subsumed = True
                break
        if not subsumed:
            filtered.append(rule_i)

    print(f"Regole post sanity: {len(filtered)}/{len(rules)} ")
    return filtered


# --------------------------------------------------------------------------------
# PENALTY MATRIX R (Penalizza rule breaking)
# --------------------------------------------------------------------------------

def _check_atom(atom, discrete_window, t, t_next):
    lab_map = {"high": "HIGH", "mid": "MID", "low": "LOW"}
    pred = atom["pred"]
    if pred in ("high", "mid", "low"):
        s_idx = atom["sensor"] - 1
        var   = atom["var"]
        row   = t if var == "A" else t_next
        if row >= discrete_window.shape[0] or s_idx >= discrete_window.shape[1]:
            return False
        return discrete_window[row, s_idx] == lab_map[pred]
    return True


def _rule_active(rule, discrete_window, H):
    L_win = discrete_window.shape[0]
    for t in range(L_win):
        for h in range(1, H + 1):
            t_next = t + h
            if t_next >= L_win:
                continue
            ok = all(_check_atom(atom, discrete_window, t, t_next)
                     for atom in rule["body_atoms"])
            if ok:
                return True
    return False


def build_penalty_matrix(aleph_rules, discrete_matrix, X_fit,
                          keep_idx, H, L, stride,
                          spade_structured, invvocab):
    D_feat = X_fit.shape[1]
    N_fit  = X_fit.shape[0]
    R      = np.zeros((D_feat, D_feat), dtype=np.float32)

    for ridx, rule in enumerate(aleph_rules):
        mask = np.zeros(N_fit, dtype=bool)
        for i in range(N_fit):
            start = i * stride
            end   = start + L
            if end > discrete_matrix.shape[0]:
                continue
            win = discrete_matrix[start:end]
            if rule["body_atoms"]:
                if _rule_active(rule, win, H):
                    mask[i] = True
            elif rule["body_patterns"]:
                all_active = True
                for pid in rule["body_patterns"]:
                    if pid >= len(spade_structured):
                        all_active = False
                        break
                    pattern = spade_structured[pid]
                    found   = False
                    for t in range(win.shape[0] - len(pattern) + 1):
                        ok = True
                        for step_i, step_ids in enumerate(pattern):
                            for iid in step_ids:
                                raw = str(invvocab.get(iid, ""))
                                m   = re.match(r"S(\d+)(LOW|MID|HIGH)", raw)
                                if m:
                                    s = int(m.group(1)) - 1
                                    v = m.group(2)
                                    if s < win.shape[1] and win[t+step_i, s] != v:
                                        ok = False
                                        break
                            if not ok:
                                break
                        if ok:
                            found = True
                            break
                    if not found:
                        all_active = False
                        break
                if all_active:
                    mask[i] = True

        n = mask.sum()
        print(f"Regola {ridx+1}: {n}/{N_fit} finestre attive")
        if n > 0:
            X_r = X_fit[mask]
            R  += (X_r.T @ X_r) / N_fit

    return R


# --------------------------------------------------------------------------------
# CLOSED FORM READOUT per "allenare" test set
# --------------------------------------------------------------------------------

def solve_readout(X_fit, y_fit, R, lam):
    XtX = X_fit.T @ X_fit
    XtY = X_fit.T @ y_fit          # ← aggiunto qui
    scale = np.trace(XtX) / (np.trace(R) + 1e-8)
    A = XtX + lam * (R * scale)
    W_out, _, _, _ = np.linalg.lstsq(A, XtY, rcond=None)
    return W_out.astype(np.float32)



# --------------------------------------------------------------------------------
# ASP ZERO-VIOLATION CHECK
# Paper: "never violates a single mined rule during months-long test runs" -----> NON RISPETTATO, SPIEGATO PERCHE' IN PAPER
# --------------------------------------------------------------------------------

#Costruisce programma ASP dalle regole filtrate
def build_asp_program(rules: list) -> str:
    lines = ["ASP Rule Program"]
    for rule in rules:
        conf = rule.get("confidence", 1.0)
        lines.append(f"% confidence={conf:.2f}")
        lines.append(f"future_val(A) :- {rule['body_str']}.")
        lines.append("")
    return "\n".join(lines)


def check_zero_violations(predictions: np.ndarray,
                           rules: list,
                           discrete_matrix: np.ndarray,
                           X_phys: np.ndarray,
                           target_phys_col: int,
                           drop_threshold: float,
                           horizon: int) -> dict:
    N = min(len(predictions), discrete_matrix.shape[0] - horizon)
    violations     = 0
    active_total   = 0

    for i in range(N):
        # Finestra discreta test
        start = i * STRIDE
        end   = start + L
        if end > discrete_matrix.shape[0]:
            continue
        win = discrete_matrix[start:end]

        # Verifica se almeno una regola è attiva
        rule_fires = False
        for rule in rules:
            if rule["body_atoms"] and _rule_active(rule, win, horizon):
                rule_fires = True
                break

        if rule_fires:
            active_total += 1
            pred_val  = float(predictions[i].flat[0] if hasattr(predictions[i], 'flat') else predictions[i])
            curr_val  = float(X_phys[i, target_phys_col]) if i < len(X_phys) else pred_val
            future_val = float(X_phys[i + HORIZON, target_phys_col]) if i + HORIZON < len(X_phys) else curr_val
            # Violazione: regola dice DROP ma predizione è >= valore attuale cioè il modello NON prevede un drop quando la regola dice che ci sarà
            if pred_val >= curr_val:
                violations += 1
    rate = violations / max(active_total, 1)
    print(f"Finestre con regola attiva: {active_total}/{N}")
    print(f"Violazioni: {violations}  rate={rate:.4f}")
    print(f"{'zero-violation OK' if violations == 0 else 'WARN: violazioni presenti NOT OK'}")
    return {"violations": violations, "active_total": active_total, "rate": rate}


# --------------------------------------------------------------------------------
# INFERENZA PER PREDIZIONE VALORI FUTURI
# --------------------------------------------------------------------------------

def predict_next(z_window: np.ndarray, W_out: np.ndarray) -> np.ndarray:
    grid      = z_window.reshape(H_GRID, W_GRID)
    g_min, g_max = grid.min(), grid.max()
    grid_norm = (grid - g_min) / (g_max - g_min + 1e-8)
    state     = evolve_reservoir_C(grid_norm, K_STEPS).reshape(-1)
    x_bias    = np.append(state, 1.0).astype(np.float32)
    return x_bias @ W_out


# --------------------------------------------------------------------------------
# MAIN per output vari -----> per modificare in console, da mettere su paper
# --------------------------------------------------------------------------------

if __name__ == "__main__":

    np.random.seed(1985)

    # Carica output Stage A
    with open(OUT_DIR / "Z_train.pkl", "rb") as f:
        Z_train = np.asarray(pickle.load(f), dtype=np.float32)
    with open(OUT_DIR / "Z_test.pkl", "rb") as f:
        Z_test = np.asarray(pickle.load(f), dtype=np.float32)
    with open(OUT_DIR / "meta.pkl", "rb") as f:
        meta = pickle.load(f)
    print(f"Stage A Z_train={Z_train.shape}  Z_test={Z_test.shape}  meta={meta}")

    # Carica output Stage B
    with open(OUT_DIR / "spade_structured.pkl", "rb") as f:
        spade_structured = pickle.load(f)
    with open(OUT_DIR / "invvocab.pkl", "rb") as f:
        invvocab = pickle.load(f)
    with open(OUT_DIR / "discrete_matrix.pkl", "rb") as f:
        discrete_matrix = pickle.load(f)
    with open(OUT_DIR / "keep_idx.pkl", "rb") as f:
        keep_idx = pickle.load(f)
    with open(OUT_DIR / "aleph_output.txt", "r", encoding="utf-8") as f:
        aleph_output_text = f.read()
    print(f"Stage B {len(spade_structured)} pattern  discrete_matrix {discrete_matrix.shape}  keep_idx {keep_idx}")


    # Carica feature fisiche
    with open(OUT_DIR / "X_normalized.pkl", "rb") as f:
        X_phys_train = np.asarray(pickle.load(f), dtype=np.float32)
    with open(OUT_DIR / "X_normalized_test.pkl", "rb") as f:
        X_phys_test = np.asarray(pickle.load(f), dtype=np.float32)


    # Costruisce discrete_matrix per il test set
    print(f"\n# --------------------------------------------------------------------------------")
    print("Discretizzazione test set")

    discrete_matrix_test = build_discrete_matrix(Z_test, disc_window=50)
    print(f"  discrete_matrix_test shape: {discrete_matrix_test.shape}")

    # Design matrix
    print(f"\n# --------------------------------------------------------------------------------")
    print("Design matrix X secondo dCNN reservoir (binario)")

    X_des, res_states = build_design_matrix(Z_train)
    N_fit = Z_train.shape[0] - HORIZON
    X_fit = X_des[:N_fit]
    y_fit = X_phys_train[HORIZON:N_fit + HORIZON, TARGET_PHYS_COL:TARGET_PHYS_COL+1]
    print(f"Target fisico: col {TARGET_PHYS_COL}  shape={y_fit.shape}")
    print(f"X_fit={X_fit.shape}  y_fit={y_fit.shape}")

    # Parsing + confidence filter + SAT sanity
    print(f"\n# --------------------------------------------------------------------------------")
    print(" Regole ILP + parsing + confidence filter + SAT sanity")

    aleph_rules_raw = parse_aleph_rules(aleph_output_text)
    print(f"Regole pre-filtro: {len(aleph_rules_raw)}")

    # confidence filter
    aleph_rules_conf = filter_rules_confidence(
        aleph_rules_raw, discrete_matrix, X_phys_train,
        TARGET_PHYS_COL, drop_threshold=0.10, H=HORIZON,
        threshold=CONFIDENCE_THR
    )

    # SAT sanity filter
    aleph_rules = sat_sanity_filter(aleph_rules_conf)
    print(f"Regole finali: {len(aleph_rules)}")

    # Salva programma ASP
    asp_program = build_asp_program(aleph_rules)
    with open(OUT_DIR / "rules.asp", "w", encoding="utf-8") as f:
        f.write(asp_program)


    # Penalty matrix R
    print(f"\n# --------------------------------------------------------------------------------")
    print("Penalty matrix R da regole filtrate")

    if aleph_rules:
        discrete_matrix_full = build_discrete_matrix(Z_train, disc_window=50)
        print(f"  discrete_matrix_full shape: {discrete_matrix_full.shape}")
        R = build_penalty_matrix(
            aleph_rules, discrete_matrix_full, X_fit,
            keep_idx, HORIZON, L, STRIDE,
            spade_structured, invvocab
    )
    else:
        R = np.zeros((X_fit.shape[1], X_fit.shape[1]), dtype=np.float32)
    print(f"R shape: {R.shape}  ||R||_F = {np.linalg.norm(R):.4f}")

    # Closed-form readout
    print(f"\n# --------------------------------------------------------------------------------")
    print(f"Closed form readout FORMULA W = (X'X + λR)^-1 X'y   [λ={LAMBDA:.0e}]")

    XtX = X_fit.T @ X_fit
    print(f"||X'X||_F  = {np.linalg.norm(XtX):.4f}")
    print(f"||R||_F    = {np.linalg.norm(R):.4f}")
    print(f"ratio      = {np.trace(XtX)/(np.trace(R)+1e-8):.2f}")

    W_out      = solve_readout(X_fit, y_fit, R, LAMBDA)
    W_baseline = solve_readout(X_fit, y_fit, np.zeros_like(R), LAMBDA)
    mse_train  = float(np.mean((y_fit - X_fit @ W_out) ** 2))
    mse_base   = float(np.mean((y_fit - X_fit @ W_baseline) ** 2))
    print(f"MSE train CON regole:    {mse_train:.6f}")
    print(f"MSE train SENZA regole:  {mse_base:.6f}")

    # Salva
    for fname, obj in [("W_readout.pkl", W_out),
                        ("stage_c_predictions.pkl", X_des @ W_out),
                        ("stage_c_R.pkl", R)]:
        with open(OUT_DIR / fname, "wb") as f:
            pickle.dump(obj, f)
        print(f"  Salvato → {OUT_DIR / fname}")

    # ── [5/5] Inference + ASP zero-violation check ───────────────────────────
    print(f"\n# --------------------------------------------------------------------------------")
    print("Inference with ASP zero-violation check")


    preds_train = X_des[:N_fit] @ W_out

    print("\nASP Train set:")
    asp_train = check_zero_violations(
        preds_train, aleph_rules, discrete_matrix,
        X_phys_train, TARGET_PHYS_COL, 0.10, HORIZON
    )

    # Test
    X_des_test, res_test = build_design_matrix(Z_test)
    N_test     = Z_test.shape[0]
    X_fit_test = X_des_test[:N_test - HORIZON]
    y_fit_test = X_phys_test[HORIZON:N_test, TARGET_PHYS_COL:TARGET_PHYS_COL+1]
    preds_test      = X_fit_test @ W_out
    preds_base_test = X_fit_test @ W_baseline
    mse_test      = float(np.mean((y_fit_test - preds_test) ** 2))
    mse_base_test = float(np.mean((y_fit_test - preds_base_test) ** 2))
    print(f"\nMSE test CON regole:  {mse_test:.6f}")
    print(f"MSE test SENZA regole:  {mse_base_test:.6f}")

    print("\nASP Test set:")
    asp_test = check_zero_violations(
        preds_test, aleph_rules, discrete_matrix_test,
        X_phys_test, TARGET_PHYS_COL, 0.10, HORIZON
    )

    # Demo edge
    pred_demo = predict_next(Z_train[-1], W_out)


    # Riepilogo finale
    delta = mse_base_test - mse_test
    print(f"\n# --------------------------------------------------------------------------------")
    print(f"\n MSE train CON regole:   {mse_train:.6f}")
    print(f"MSE train SENZA regole:  {mse_base:.6f}")
    print(f"MSE test CON regole:  {mse_test:.6f}  (celle mai viste)")
    print(f"MSE test SENZA regole:  {mse_base_test:.6f}  (celle mai viste)")
    print(f"λ   : {LAMBDA:.0e}")
    print(f"Δ MSE test (regole aiutano se > 0): {delta:+.6f}")
    print(f"Regole usate: {len(aleph_rules)}  (post-filtro + SAT sanity)")
    print(f"Violazioni ASP train: {asp_train['violations']}/{asp_train['active_total']}")
    print(f"Violazioni ASP test:  {asp_test['violations']}/{asp_test['active_total']}")
    print(f"\n# --------------------------------------------------------------------------------")