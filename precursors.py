"""
Physical precursor features for solar cycle forecasting, built causally.

Sources (download manually once, commit the snapshots with their dates):
  aa index (monthly means, 1868-present):
     ISGI: https://isgi.unistra.fr  (Data download -> aa -> monthly means)
     or NOAA NCEI's aa monthly means file.
     Expected text format per line: year month value   (comment lines ok)
  WSO polar fields (1976-present):
     http://wso.stanford.edu/Polar.html  ->  polar field data file
     Expected: a timestamp containing YYYY:MM:DD, then three numbers
     (N, S, average). Check with `head data/wso_polar.dat` and adjust
     load_wso_polar() if the layout differs.

All features at month index t are computed from months STRICTLY BEFORE t,
so they can be used at a forecast origin t without leakage.

Feature vector (6 dims), scaled by fixed documented constants:
  0  aa_mean36   mean aa over the 36 months before t            / 30 nT
  1  aa_min60    min of 13-mo trailing-smoothed aa over 60 mo   / 30 nT
                 (Ohl's precursor family)
  2  aa_flag     1 if aa data covers that window, else 0
  3  pf_mean36   mean |polar field (N-S)/2| over 36 months      / 100
  4  pf_flag     1 if polar data covers >= 24 of those months
  5  ssn_max132  max causally smoothed SSN over the past 132 mo / 300
                 (previous-cycle amplitude proxy)
"""

import re

import numpy as np
import pandas as pd

AA_SCALE, PF_SCALE, SSN_SCALE = 30.0, 100.0, 300.0
N_FEATURES = 6


_NUM = re.compile(r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$")


def load_aa_monthly(path):
    """Parse aa index data and return MONTHLY MEANS.

    Accepts, line by line:
      - 'year month value'            (monthly means)
      - 'YYYY-MM value'               (monthly means)
      - IAGA-2002 / ISGI daily or 3-hourly rows:
        'YYYY-MM-DD HH:MM:SS(.sss) DOY value [flags]'  ->  the LAST numeric
        token is taken as the value.
    Comment/header lines and sentinel values (>= 999 or negative) are
    skipped. Sub-monthly data are averaged into monthly means, so daily or
    3-hourly downloads work unchanged."""
    years, months, vals = [], [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line or line[0] in "#|*":
            continue
        toks = [t for t in re.split(r"[,\s;]+", line) if t]
        if len(toks) < 2:
            continue
        try:
            if re.match(r"^\d{4}-\d{2}", toks[0]):          # date token
                y, m = int(toks[0][:4]), int(toks[0][5:7])
                nums = [t for t in toks[1:] if _NUM.match(t)]
                if not nums:
                    continue
                # ISGI IAGA-2002 rows are DATE TIME DOY aa [Kpa Aa CK...]:
                # numeric tokens are [DOY, aa, Aa], so take the one right
                # after DOY. A plain 'YYYY-MM value' row has one numeric.
                v = float(nums[1]) if len(nums) >= 2 else float(nums[0])
            else:                                            # year month value
                y, m, v = int(toks[0]), int(toks[1]), float(toks[2])
        except (ValueError, IndexError):
            continue
        if 1800 <= y <= 2100 and 1 <= m <= 12 and 0 <= v < 999:
            years.append(y); months.append(m); vals.append(v)
    if not vals:
        raise ValueError(f"No aa rows parsed from {path}; check the format.")
    return _monthly_mean(np.array(years), np.array(months), vals)


def _monthly_mean(years, months, vals):
    """Average all rows falling in the same month: identity for monthly
    input, correct aggregation for daily or 3-hourly input."""
    idx = pd.PeriodIndex(
        pd.to_datetime({"year": years, "month": months, "day": 1}), freq="M"
    )
    return pd.Series(vals, index=idx).groupby(level=0).mean().sort_index()


def load_wso_polar(path):
    """Parse WSO polar field observations (wso.stanford.edu/Polar.html,
    saved page or raw text). Rows look like:

      1976:05:31_21h:07m:13s   89N -126S  108Avg  20nhz filt: 111Nf -92Sf 101Avgf

    The first token is a timestamp; values carry suffixes (N, S, Avg and
    the 20nhz-filtered Nf, Sf, Avgf). We take the FILTERED average Avgf
    when present (the filter removes the annual geometric projection
    artifact), else Avg, and return monthly means of its absolute value.
    HTML lines in a saved page don't match the timestamp pattern and are
    skipped."""
    pat = re.compile(r"^(\d{4}):(\d{2}):(\d{2})")
    years, months, vals = [], [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        toks = line.split()
        if not toks:
            continue
        m = pat.match(toks[0])
        if not m:
            continue
        val = None
        for suffix in ("Avgf", "Avg"):
            for t in toks[1:]:
                if t.endswith(suffix) and not (
                    suffix == "Avg" and t.endswith("Avgf")
                ):
                    try:
                        val = float(t[: -len(suffix)])
                    except ValueError:
                        val = None
                    break
            if val is not None:
                break
        if val is None:
            continue
        years.append(int(m.group(1)))
        months.append(int(m.group(2)))
        vals.append(abs(val))
    if not vals:
        raise ValueError(f"No polar rows parsed from {path}; check format "
                         "with `head` and adjust load_wso_polar().")
    return _monthly_mean(np.array(years), np.array(months), vals)


def build_feature_matrix(dates, raw_ssn, aa=None, polar=None,
                         smooth_window=13):
    """(n_months, 6) float32 matrix; row t uses only months < t."""
    n = len(dates)
    idx = pd.PeriodIndex(dates, freq="M")

    def align(series):
        if series is None:
            return np.full(n, np.nan)
        return series.reindex(idx).to_numpy(dtype=float)

    aa_v, pf_v = align(aa), align(polar)
    ssn_sm = (pd.Series(raw_ssn)
              .rolling(smooth_window, min_periods=1).mean().to_numpy())

    # shift(1) makes every rolling stat end at month t-1: strictly causal
    aa_s = pd.Series(aa_v).shift(1)
    pf_s = pd.Series(pf_v).shift(1)
    ssn_s = pd.Series(ssn_sm).shift(1)

    aa_mean36 = aa_s.rolling(36, min_periods=24).mean()
    aa_sm13 = aa_s.rolling(13, min_periods=7).mean()
    aa_min60 = aa_sm13.rolling(60, min_periods=36).min()
    aa_flag = aa_mean36.notna().astype(float)

    pf_mean36 = pf_s.rolling(36, min_periods=24).mean()
    pf_flag = pf_s.rolling(36, min_periods=1).count().ge(24).astype(float)

    ssn_max132 = ssn_s.rolling(132, min_periods=60).max()

    feats = np.column_stack([
        (aa_mean36 / AA_SCALE).fillna(0.0),
        (aa_min60 / AA_SCALE).fillna(0.0),
        aa_flag,
        (pf_mean36 / PF_SCALE).fillna(0.0),
        pf_flag,
        (ssn_max132 / SSN_SCALE).fillna(0.0),
    ]).astype(np.float32)
    assert feats.shape == (n, N_FEATURES)
    return feats


def attach_features(split, features, origin_idx, input_len):
    """Add per-window precursor vectors to a make_origin_split() dict.

    Training window i has its forecast origin at month i + input_len, so its
    feature row is features[i + input_len]; the test vector is the row at
    the evaluation origin itself.
    """
    n = len(split["X_train"])
    split["C_train"] = features[input_len: input_len + n]
    split["c_test"] = features[origin_idx: origin_idx + 1]
    return split
