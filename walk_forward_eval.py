"""
Walk-forward hindcast of solar cycles 21-25.

For each forecast origin (a cycle minimum), the model is trained from
scratch on data strictly before the origin, with smoothing and scaling
computed as they would have been on that date, then asked to forecast the
next 132 months. This replaces the single 85/15 split of overlapping
windows, which placed near-duplicate windows on both sides of the split.

Metrics per cycle (all on the raw-unit, centered-smoothed truth):
  rmse          RMSE over the 132-month horizon
  amp_err       predicted-minus-true amplitude of the cycle maximum
  timing_err    months between predicted and true month of maximum
  coverage_95   fraction of months whose truth falls in the 95% interval
                (should be ~0.95 if the uncertainty is calibrated)
  crps          mean continuous ranked probability score (Gaussian form);
                lower is better, and it rewards calibration, not just accuracy

Baseline: climatology (the mean of all complete cycles observed before the
origin, aligned at their minima). A model that cannot beat this has no skill.

Run:  python walk_forward_eval.py [--epochs 40] [--source local_silso.csv]
"""

import argparse
import math
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

torch.backends.mkldnn.enabled = False

from data_loader import (SILSO_URL, SolarDataset, centered_smooth,
                         load_silso, make_origin_split)
from models.wavenet_vrnn import WaveNetVRNN, elbo_loss

# Month of minimum preceding each cycle (consensus values; VERIFY against
# SILSO's published cycle table before the paper and cite it).
CYCLE_MINIMA = {
    16: "1923-08",
    17: "1933-09",
    18: "1944-02",
    19: "1954-04",
    20: "1964-10",
    21: "1976-03",
    22: "1986-09",
    23: "1996-05",
    24: "2008-12",
    25: "2019-12",
}

INPUT_LEN, FORECAST_LEN = 528, 132
MC_SAMPLES = 200  # latent draws for the predictive distribution


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def crps_gaussian(y, mu, sigma):
    """Closed-form CRPS for a Gaussian predictive distribution."""
    z = (y - mu) / sigma
    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    return float(np.mean(sigma * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))))


def train_model(split, epochs, device, seed):
    set_seed(seed)
    model = WaveNetVRNN(forecast_len=FORECAST_LEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    loader = DataLoader(SolarDataset(split["X_train"], split["Y_train"]),
                        batch_size=32, shuffle=True)
    model.train()
    for epoch in range(epochs):
        tot = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            mu, logvar, q, p = model(bx)
            loss, nll, kl = elbo_loss(mu, logvar, by, q, p)
            loss.backward()
            opt.step()
            tot += loss.item() * len(bx)
        print(f"    epoch {epoch + 1:02d}/{epochs}  loss {tot / len(loader.dataset):.4f}")
    return model


def predict(model, split, device):
    """Predictive distribution by Monte Carlo over the latent z.

    Total predictive variance = Var over samples of the decoder mean
    (epistemic, from z) + mean of the decoder variances (aleatoric).
    """
    model.eval()
    x = torch.as_tensor(split["test_input"]).to(device)
    mus, vars_ = [], []
    with torch.no_grad():
        for _ in range(MC_SAMPLES):
            mu, logvar, _, _ = model(x)
            mus.append(mu.cpu().numpy().ravel())
            vars_.append(np.exp(logvar.cpu().numpy().ravel()))
    mus, vars_ = np.stack(mus), np.stack(vars_)
    mean_norm = mus.mean(axis=0)
    var_norm = mus.var(axis=0) + vars_.mean(axis=0)

    scaler = split["scaler"]
    mean = scaler.inverse_transform(mean_norm)
    sigma = np.sqrt(var_norm) * scaler.scale_range  # exact for min-max scaling
    return np.clip(mean, 0, None), sigma


def climatology_baseline(raw, origin_idx, minima_indices):
    """Mean of the FORECAST_LEN months following each earlier minimum."""
    prev = [raw[m: m + FORECAST_LEN] for m in minima_indices
            if m + FORECAST_LEN <= origin_idx]
    if not prev:
        return None
    return np.mean(np.stack(prev), axis=0)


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
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default=SILSO_URL,
                    help="SILSO URL or local CSV snapshot")
    args = ap.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Device: {device}")

    df = load_silso(args.source)
    raw = df["SSN"].to_numpy()
    dates = df["Date"]
    # Evaluation truth: the community-standard centered smoothing, computed
    # after the fact. Legitimate for the TRUTH; never for model inputs.
    truth_smoothed = centered_smooth(raw)

    minima_idx = {c: int(np.flatnonzero(dates == pd.Period(m, freq="M"))[0])
                  for c, m in CYCLE_MINIMA.items()}

    rows = []
    for cycle, origin in minima_idx.items():
        if origin + FORECAST_LEN > len(raw):
            print(f"Cycle {cycle}: future not fully observed yet, skipping.")
            continue
        print(f"\nCycle {cycle}: origin {CYCLE_MINIMA[cycle]} "
              f"(index {origin}), training on {origin} months of history")
        split = make_origin_split(raw, origin, INPUT_LEN, FORECAST_LEN)
        print(f"    {len(split['X_train'])} training windows")

        model = train_model(split, args.epochs, device, args.seed)
        mean, sigma = predict(model, split, device)
        truth = truth_smoothed[origin: origin + FORECAST_LEN]

        res = {"cycle": cycle, **evaluate_cycle(mean, sigma, truth)}

        clim = climatology_baseline(raw, origin, list(minima_idx.values()))
        if clim is not None:
            res["rmse_climatology"] = float(
                np.sqrt(np.mean((clim - truth) ** 2)))
        rows.append(res)

        np.savez(f"forecast_cycle{cycle}.npz",
                 mean=mean, sigma=sigma, truth=truth)

    results = pd.DataFrame(rows).set_index("cycle")
    results.to_csv("walk_forward_results.csv")
    print("\n=== Walk-forward results ===")
    print(results.round(3).to_string())
    print("\nRead coverage_95 against 0.95 and rmse against rmse_climatology:"
          "\nskill means beating climatology WITH honest intervals.")


if __name__ == "__main__":
    main()
