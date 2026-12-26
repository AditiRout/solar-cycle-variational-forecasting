"""End-to-end smoke test on synthetic data. Verifies shapes, training step,
MC prediction, metrics, and the causality of the conv stack. Not a quality
benchmark."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_loader import SolarDataset, make_origin_split
from models.wavenet_vrnn import WaveNetVRNN, elbo_loss, WaveNetFeatureExtractor
from walk_forward_eval import evaluate_cycle, predict_ensemble

# --- 1. Causality check: perturbing a future input must not change past outputs
fe = WaveNetFeatureExtractor()
fe.eval()
x = torch.randn(1, 528, 1)
with torch.no_grad():
    base = fe(x)
    x2 = x.clone()
    x2[0, 400:, 0] += 100.0          # large perturbation from t=400 onward
    pert = fe(x2)
diff_before = (base[0, :400] - pert[0, :400]).abs().max().item()
assert diff_before == 0.0, f"NOT causal: past outputs changed by {diff_before}"
print("causality check passed: outputs before t=400 unchanged")

# --- 2. Pipeline on a synthetic 11-year-ish oscillation, 800 months
rng = np.random.default_rng(0)
t = np.arange(800)
raw = 80 * (1 + np.sin(2 * np.pi * t / 132)) / 2 + rng.normal(0, 5, 800)
raw = np.clip(raw, 0, None)

split = make_origin_split(raw, origin_idx=660 + 5, input_len=528,
                          forecast_len=132)
print(f"training windows: {len(split['X_train'])}, "
      f"test input shape: {split['test_input'].shape}")

device = torch.device("cpu")
model = WaveNetVRNN(forecast_len=132)
opt = torch.optim.Adam(model.parameters(), lr=5e-4)
loader = DataLoader(SolarDataset(split["X_train"], split["Y_train"]),
                    batch_size=4, shuffle=True)
model.train()
for bx, by in loader:
    opt.zero_grad()
    mu, logvar, q, p = model(bx)
    loss, nll, kl = elbo_loss(mu, logvar, by, q, p)
    loss.backward()
    # variance head must now receive gradient
    grad = model.decoder[-1].weight.grad
    assert grad is not None and grad[132:].abs().sum() > 0, \
        "variance head got no gradient"
    opt.step()
print(f"one training pass ok, last loss {loss.item():.4f} "
      f"(nll {nll.item():.4f}, kl {kl.item():.4f}); variance head trains")

# --- 3. MC prediction + metrics
import walk_forward_eval as wfe
wfe.MC_SAMPLES = 10
mean, sigma = predict_ensemble([model], split, device, use_precursors=False)
truth = raw[665: 665 + 132]
res = evaluate_cycle(mean, sigma, truth)
assert np.all(np.isfinite(mean)) and np.all(sigma > 0)
assert 0.0 <= res["coverage_95"] <= 1.0
print("prediction + metrics ok:", {k: round(v, 3) for k, v in res.items()})

# --- 4. Precursor-conditioned variant compiles and trains
model_c = WaveNetVRNN(forecast_len=132, precursor_dim=3)
bx, by = next(iter(loader))
c = torch.randn(len(bx), 3)
mu, logvar, q, p = model_c(bx, c)
loss, _, _ = elbo_loss(mu, logvar, by, q, p)
loss.backward()
print("precursor-conditioned prior ok")

print("\nALL SMOKE TESTS PASSED")
