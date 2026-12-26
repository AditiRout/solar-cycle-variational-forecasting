"""Smoke test for the precursor + ensemble + early-stopping stage, on
synthetic data. Verifies parsers, causality of features, feature
attachment, and one short ensemble run in both modes."""

import os
import tempfile

import numpy as np
import pandas as pd
import torch

from data_loader import make_origin_split
from precursors import (N_FEATURES, attach_features, build_feature_matrix,
                        load_aa_monthly, load_wso_polar)

rng = np.random.default_rng(1)

# --- 1. Parsers on synthetic files in the two expected formats
with tempfile.TemporaryDirectory() as td:
    aa_path = os.path.join(td, "aa.txt")
    with open(aa_path, "w") as f:
        f.write("# comment line\nYEAR MONTH VALUE\n")
        for y in range(1900, 1990):
            for m in range(1, 13):
                f.write(f"{y} {m} {15 + 10 * np.sin(y / 2):.1f}\n")
    aa = load_aa_monthly(aa_path)
    assert len(aa) == 90 * 12 and aa.index.freqstr.startswith("M")

    # IAGA-2002-style daily rows must aggregate to monthly means
    aa2_path = os.path.join(td, "aa_daily.txt")
    with open(aa2_path, "w") as f:
        f.write("# IAGA2002-ish header\nDATE TIME DOY aa\n")
        for d in range(1, 31):
            f.write(f"1900-01-{d:02d} 00:00:00.000 {d:03d} {float(d):.1f}\n")
        f.write("1900-01-31 00:00:00.000 031 99999.0\n")   # sentinel: skip
    aa2 = load_aa_monthly(aa2_path)
    assert len(aa2) == 1 and abs(aa2.iloc[0] - 15.5) < 1e-9, aa2

    pf_path = os.path.join(td, "polar.dat")
    with open(pf_path, "w") as f:
        f.write("<html><pre>\nLast updated Mon Aug 10 2026\n")
        for y in range(1976, 1990):
            for m in range(1, 13):
                f.write(f"{y}:{m:02d}:15_21h:07m:13s   89N -126S  108Avg"
                        f"   20nhz filt:  111Nf  -92Sf  101Avgf\n")
        f.write("</pre></html>\n")
    pf = load_wso_polar(pf_path)
    # must pick the filtered average (101), not timestamp digits or Avg
    assert len(pf) == 14 * 12 and abs(pf.iloc[0] - 101.0) < 1e-9, pf.head()
print("parsers ok")

# --- 2. Feature matrix: shape, causality, flags
n = 1800
dates = pd.period_range("1850-01", periods=n, freq="M")
raw = np.clip(80 * (1 + np.sin(2 * np.pi * np.arange(n) / 132)) / 2
              + rng.normal(0, 5, n), 0, None)
feats = build_feature_matrix(dates, raw, aa=aa, polar=pf)
assert feats.shape == (n, N_FEATURES) and np.isfinite(feats).all()

# causality: changing raw SSN at month t must not change features at <= t
t = 1000
raw2 = raw.copy(); raw2[t] += 500
feats2 = build_feature_matrix(dates, raw2, aa=aa, polar=pf)
assert np.array_equal(feats[: t + 1], feats2[: t + 1]), \
    "feature at <= t changed when SSN at t changed: not causal"
# polar flag must be 0 before 1976 data could accumulate
i1970 = dates.get_loc(pd.Period("1970-01", freq="M"))
assert feats[i1970, 4] == 0.0
print("feature matrix ok (causal; flags behave)")

# --- 3. attach_features alignment
split = make_origin_split(raw, origin_idx=1700, input_len=528,
                          forecast_len=132)
attach_features(split, feats, 1700, 528)
assert split["C_train"].shape == (len(split["X_train"]), N_FEATURES)
assert split["c_test"].shape == (1, N_FEATURES)
# window i's origin is i+528: first row must equal feats[528]
assert np.array_equal(split["C_train"][0], feats[528])
print("attach_features ok")

# --- 4. One tiny ensemble run in both modes via train_one/predict_ensemble
import walk_forward_eval as wfe
wfe.MC_SAMPLES = 5


class A:  # minimal args
    epochs, patience, ensemble = 2, 2, 2


dev = torch.device("cpu")
for mode in (False, True):
    models = [wfe.train_one(split, A, dev, seed=k, use_precursors=mode)
              for k in range(2)]
    mean, sigma = wfe.predict_ensemble(models, split, dev, mode)
    assert mean.shape == (132,) and np.all(sigma > 0) \
        and np.all(np.isfinite(mean))
    print(f"ensemble run ok (precursors={mode})")

print("\nALL PRECURSOR SMOKE TESTS PASSED")
