"""
Leakage-free data pipeline for solar cycle forecasting.

Fixes relative to the original version:
  1. Smoothing is CAUSAL (trailing 13-month mean), so the value at month t
     uses only months t-12 ... t. The centered 13-month filter used before
     injected 6 months of future information into every input.
  2. The scaler is fit ONLY on data before the forecast origin, inside
     make_origin_split(). The global fit used before told the model the
     amplitude of cycles it was later tested on.
  3. There is no random or percentage train/test split of overlapping
     windows. Evaluation is organized around explicit forecast origins
     (cycle minima); training windows must end strictly before the origin.

Note on the target definition: the community-standard "smoothed SSN" is the
CENTERED 13-month filter. Using a trailing filter makes the series lag it by
~6 months. For the paper, state this explicitly, or evaluate against the
centered-smoothed truth computed AFTER the fact (that is legitimate: the
truth may use future data; the model inputs may not).
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SILSO_URL = "https://www.sidc.be/silso/INFO/snmtotcsv.php"


def load_silso(source=SILSO_URL):
    """Load SILSO v2.0 monthly mean total sunspot number.

    `source` may be the SILSO URL or a local CSV path (recommended: download
    once, commit the snapshot, and record the download date for the paper).
    """
    col_names = ["Year", "Month", "FractionalYear", "SSN",
                 "StdDev", "Observations", "Definitive"]
    df = pd.read_csv(source, sep=";", header=None, names=col_names)
    df["SSN"] = df["SSN"].replace([-1.0, -1], np.nan).interpolate()
    # Month index as pandas Periods for unambiguous date arithmetic
    # (built via to_datetime: the PeriodIndex fields constructor was
    # removed in pandas 3)
    dates = pd.to_datetime(
        {"year": df["Year"].astype(int), "month": df["Month"].astype(int),
         "day": 1}
    )
    df["Date"] = dates.dt.to_period("M")
    return df


def causal_smooth(x, window=13):
    """Trailing moving average: output[t] = mean(x[t-window+1 : t+1]).

    Uses only past and present values. min_periods=1 avoids NaNs at the
    start without borrowing future data (early values are just less smooth).
    """
    return pd.Series(x).rolling(window=window, min_periods=1).mean().to_numpy()


def centered_smooth(x, window=13):
    """Standard centered 13-month filter. ONLY for building the evaluation
    truth after the fact - never for model inputs."""
    return (
        pd.Series(x)
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )


class MinMaxFitOnTrain:
    """Min-max scaler whose statistics come only from the data passed to
    fit(). Kept deliberately minimal so there is no way to fit on test data
    by accident."""

    def fit(self, x):
        self.lo = float(np.min(x))
        self.hi = float(np.max(x))
        if self.hi <= self.lo:
            raise ValueError("Degenerate series: max <= min.")
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=np.float64) - self.lo) / (self.hi - self.lo)

    def inverse_transform(self, x):
        return np.asarray(x, dtype=np.float64) * (self.hi - self.lo) + self.lo

    @property
    def scale_range(self):
        return self.hi - self.lo


def make_training_windows(scaled, origin_idx, input_len, forecast_len, stride=1):
    """Sliding windows whose input AND target both end strictly before
    origin_idx. This is the walk-forward guarantee: nothing the model is
    trained on overlaps the period it will be evaluated on.
    """
    X, Y = [], []
    last_start = origin_idx - input_len - forecast_len
    for i in range(0, last_start + 1, stride):
        X.append(scaled[i: i + input_len])
        Y.append(scaled[i + input_len: i + input_len + forecast_len])
    if not X:
        raise ValueError(
            f"Origin index {origin_idx} leaves no room for even one training "
            f"window of {input_len}+{forecast_len} months."
        )
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)


def make_origin_split(raw_ssn, origin_idx, input_len=528, forecast_len=132,
                      smooth_window=13):
    """Build one walk-forward split anchored at a forecast origin.

    All preprocessing statistics (smoothing is causal by construction; the
    scaler is fit on data[:origin_idx] only) are computed as they would have
    been on the origin date. Returns the training windows, the single test
    input (the input_len months ending at the origin), the true future
    (origin to origin+forecast_len, in raw units), and the scaler.
    """
    smoothed = causal_smooth(raw_ssn, window=smooth_window)

    scaler = MinMaxFitOnTrain().fit(smoothed[:origin_idx])
    scaled_train_region = scaler.transform(smoothed[:origin_idx])

    X_train, Y_train = make_training_windows(
        scaled_train_region, origin_idx, input_len, forecast_len
    )

    test_input = scaler.transform(
        smoothed[origin_idx - input_len: origin_idx]
    ).astype(np.float32)[None, :, None]            # (1, input_len, 1)

    future_raw = raw_ssn[origin_idx: origin_idx + forecast_len]

    return {
        "X_train": X_train[..., None],              # (n, input_len, 1)
        "Y_train": Y_train[..., None],              # (n, forecast_len, 1)
        "test_input": test_input,
        "future_raw": np.asarray(future_raw, dtype=np.float64),
        "scaler": scaler,
    }


class SolarDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.Y = torch.as_tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
