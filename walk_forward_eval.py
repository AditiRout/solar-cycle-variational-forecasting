"""
Walk-forward hindcast of solar cycles, with or without physical precursors.

v2 additions over the first version:
  - --mode baseline|precursor: the ablation. baseline uses the N(0,I)
    latent prior; precursor conditions the prior on aa-index / WSO polar
    field / previous-amplitude features (see precursors.py). Everything
    else is identical, so the difference in the tables is attributable to
    the physics.
  - Small ensemble (--ensemble, default 3): independently seeded models
    whose Monte Carlo samples are pooled into one predictive mixture.
    MC-over-z alone understates uncertainty; ensembling is the standard
    cheap remedy.
  - Early stopping: the chronologically last 15% of training windows are
    held out as validation; training stops after --patience epochs without
    improvement and the best weights are restored. (The fixed 40 epochs
    previously overfit the variance: coverage fell as training lengthened.)

Run:
  python walk_forward_eval.py --mode baseline  --source data/silso_monthly.csv
  python walk_forward_eval.py --mode precursor --source data/silso_monthly.csv \
      --aa-file data/aa_monthly.txt --polar-file data/wso_polar.dat

Outputs: walk_forward_results_<mode>.csv, forecast_<mode>_cycleN.npz
"""

import argparse
import copy
import math
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

torch.backends.mkldnn.enabled = False  # LSTM 'could not create a primitive' on macOS

from data_loader import SILSO_URL, centered_smooth, load_silso, make_origin_split
from models.wavenet_vrnn import WaveNetVRNN, elbo_loss
from precursors import (N_FEATURES, attach_features, build_feature_matrix,
                        load_aa_monthly, load_wso_polar)

# Month of minimum preceding each cycle (consensus values; VERIFY against
# SILSO's published cycle table before the paper and cite it).
CYCLE_MINIMA = {
    16: "1923-08", 17: "1933-09", 18: "1944-02", 19: "1954-04",
    20: "1964-10", 21: "1976-03", 22: "1986-09", 23: "1996-05",
    24: "2008-12", 25: "2019-12",
}

INPUT_LEN, FORECAST_LEN = 528, 132
MC_SAMPLES = 100          # latent draws per ensemble member
VAL_FRACTION = 0.15       # chronologically last windows -> validation


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def crps_gaussian(y, mu, sigma):
    z = (y - mu) / sigma
    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    return float(np.mean(sigma * (z * (2 * cdf - 1) + 2 * pdf
                                  - 1 / math.sqrt(math.pi))))


class WindowsC(Dataset):
    """(input, target, precursor-vector) triples; c is zeros in baseline
    mode so the loop is identical either way."""

    def __init__(self, X, Y, C):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.Y = torch.as_tensor(Y, dtype=torch.float32)
        self.C = torch.as_tensor(C, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Y[i], self.C[i]


def train_one(split, args, device, seed, use_precursors):
    set_seed(seed)
    pdim = N_FEATURES if use_precursors else 0
    model = WaveNetVRNN(forecast_len=FORECAST_LEN, precursor_dim=pdim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)

    n = len(split["X_train"])
    C = split.get("C_train")
    if C is None:
        C = np.zeros((n, N_FEATURES), dtype=np.float32)
    n_val = max(1, int(VAL_FRACTION * n))
    ds_tr = WindowsC(split["X_train"][: n - n_val],
                     split["Y_train"][: n - n_val], C[: n - n_val])
    val = WindowsC(split["X_train"][n - n_val:],
                   split["Y_train"][n - n_val:], C[n - n_val:])
    loader = DataLoader(ds_tr, batch_size=32, shuffle=True)
    vx, vy, vc = (val.X.to(device), val.Y.to(device), val.C.to(device))

    def step(bx, by, bc):
        mu, logvar, q, p = (model(bx, bc) if use_precursors else model(bx))
        return elbo_loss(mu, logvar, by, q, p)

    best_val, best_state, since_best = float("inf"), None, 0
    for epoch in range(args.epochs):
        model.train()
        for bx, by, bc in loader:
            bx, by, bc = bx.to(device), by.to(device), bc.to(device)
            opt.zero_grad()
            loss, _, _ = step(bx, by, bc)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vloss = float(np.mean([step(vx, vy, vc)[0].item()
                                   for _ in range(3)]))
        marker = ""
        if vloss < best_val - 1e-4:
            best_val, since_best = vloss, 0
            best_state = copy.deepcopy(model.state_dict())
            marker = " *"
        else:
            since_best += 1
        print(f"    seed {seed}  epoch {epoch + 1:02d}  val {vloss:.4f}{marker}")
        if since_best >= args.patience:
            print(f"    early stop at epoch {epoch + 1} "
                  f"(best val {best_val:.4f})")
            break
    model.load_state_dict(best_state)
    return model


def predict_ensemble(models, split, device, use_precursors):
    """Pool MC samples from all members into one Gaussian mixture, then
    report its mean and standard deviation per month."""
    x = torch.as_tensor(split["test_input"]).to(device)
    c = torch.as_tensor(
        split.get("c_test", np.zeros((1, N_FEATURES), np.float32))
    ).to(device)
    mus, vars_ = [], []
    with torch.no_grad():
        for model in models:
            model.eval()
            for _ in range(MC_SAMPLES):
                mu, logvar, _, _ = (model(x, c) if use_precursors
                                    else model(x))
                mus.append(mu.cpu().numpy().ravel())
                vars_.append(np.exp(logvar.cpu().numpy().ravel()))
    mus, vars_ = np.stack(mus), np.stack(vars_)
    mean_norm = mus.mean(axis=0)
    var_norm = mus.var(axis=0) + vars_.mean(axis=0)

    scaler = split["scaler"]
    mean = scaler.inverse_transform(mean_norm)
    sigma = np.sqrt(var_norm) * scaler.scale_range
    return np.clip(mean, 0, None), sigma


def climatology_baseline(raw, origin_idx, minima_indices):
    prev = [raw[m: m + FORECAST_LEN] for m in minima_indices
            if m + FORECAST_LEN <= origin_idx]
    return np.mean(np.stack(prev), axis=0) if prev else None


def evaluate_cycle(mean, sigma, truth):
    lower, upper = mean - 1.96 * sigma, mean + 1.96 * sigma
    return {
        "rmse": float(np.sqrt(np.mean((mean - truth) ** 2))),
        "amp_err": float(mean.max() - truth.max()),
        "timing_err": int(np.argmax(mean)) - int(np.argmax(truth)),
        "coverage_95": float(np.mean((truth >= lower) & (truth <= upper))),
        "crps": crps_gaussian(truth, mean, np.maximum(sigma, 1e-6)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "precursor"],
                    default="baseline")
    ap.add_argument("--epochs", type=int, default=60,
                    help="maximum epochs; early stopping decides the rest")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--ensemble", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default=SILSO_URL)
    ap.add_argument("--aa-file", default=None)
    ap.add_argument("--polar-file", default=None)
    args = ap.parse_args()

    use_precursors = args.mode == "precursor"
    if use_precursors and not args.aa_file:
        raise SystemExit("--mode precursor requires at least --aa-file")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Device: {device}   mode: {args.mode}   "
          f"ensemble: {args.ensemble}")

    df = load_silso(args.source)
    raw = df["SSN"].to_numpy()
    dates = df["Date"]
    truth_smoothed = centered_smooth(raw)

    features = None
    if use_precursors:
        aa = load_aa_monthly(args.aa_file)
        polar = load_wso_polar(args.polar_file) if args.polar_file else None
        print(f"aa index: {aa.index.min()} to {aa.index.max()}  "
              f"polar: {polar.index.min() if polar is not None else 'none'}"
              f"{' to ' + str(polar.index.max()) if polar is not None else ''}")
        features = build_feature_matrix(dates, raw, aa=aa, polar=polar)

    minima_idx = {c: int(np.flatnonzero(dates == pd.Period(m, freq="M"))[0])
                  for c, m in CYCLE_MINIMA.items()}

    rows = []
    for cycle, origin in minima_idx.items():
        if origin + FORECAST_LEN > len(raw):
            print(f"Cycle {cycle}: future not fully observed yet, skipping.")
            continue
        print(f"\nCycle {cycle}: origin {CYCLE_MINIMA[cycle]}")
        split = make_origin_split(raw, origin, INPUT_LEN, FORECAST_LEN)
        if use_precursors:
            attach_features(split, features, origin, INPUT_LEN)
        print(f"    {len(split['X_train'])} windows")

        models = [train_one(split, args, device, args.seed + k,
                            use_precursors)
                  for k in range(args.ensemble)]
        mean, sigma = predict_ensemble(models, split, device, use_precursors)
        truth = truth_smoothed[origin: origin + FORECAST_LEN]

        res = {"cycle": cycle, **evaluate_cycle(mean, sigma, truth)}
        clim = climatology_baseline(raw, origin, list(minima_idx.values()))
        if clim is not None:
            res["rmse_climatology"] = float(
                np.sqrt(np.mean((clim - truth) ** 2)))
        rows.append(res)
        np.savez(f"forecast_{args.mode}_cycle{cycle}.npz",
                 mean=mean, sigma=sigma, truth=truth)

    results = pd.DataFrame(rows).set_index("cycle")
    out = f"walk_forward_results_{args.mode}.csv"
    results.to_csv(out)
    print(f"\n=== Walk-forward results ({args.mode}) ===")
    print(results.round(3).to_string())
    print(f"\nSaved {out}. Compare baseline vs precursor on rmse, amp_err "
          "and crps; coverage_95 against 0.95.")


if __name__ == "__main__":
    main()
