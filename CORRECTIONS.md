# Corrections checklist

Everything to fix in solar-cycle-variational-forecasting, ordered by severity.
The three new files in this folder (data_loader.py, models/wavenet_vrnn.py,
walk_forward_eval.py) are drop-in replacements implementing items 1-8.

## Code: invalidates current results

1. **Variance head was untrained.** `elbo_loss` used `F.mse_loss(pred_mu,
   target)`; `pred_logvar` never appeared in the loss, so no gradient reached
   it. Fixed with heteroscedastic Gaussian NLL:
   `0.5 * mean(logvar + (y - mu)^2 / exp(logvar))`.
2. **Hand-tuned interval width.** `pred_std_np = ... * 0.15  # soft scaling
   factor` in evaluate_retrospective.py made the plotted "95% CI" arbitrary.
   Deleted; calibration is now measured (coverage, CRPS), never set.
3. **Centered smoothing leaked the future.** `rolling(13, center=True)` on the
   full series put months t+1..t+6 into the input at t. Replaced with a
   trailing (causal) 13-month mean for inputs; the centered filter is kept
   only for building the evaluation truth after the fact.
4. **Scaler fit on the full series.** `fit_transform` before splitting told
   the model the amplitude of test-period cycles. Scaler now fits only on
   data before each forecast origin.
5. **85/15 split of overlapping windows.** Adjacent windows share 527 of 528
   months, so train and test were near-duplicates. Replaced with walk-forward
   evaluation: one forecast origin per cycle minimum (cycles 21-25), training
   strictly before each origin.

## Code: correctness and claims

6. **Convolutions were not causal.** `padding=dilation` is symmetric, so each
   layer saw `dilation` steps ahead, contradicting the README. Fixed with
   left-only padding (`CausalConv1d`).
7. **Logvar clamp was dead code.** It was applied in the training loop to a
   tensor the loss ignored. Now clamped inside `forward()` so training and
   evaluation use the same bounded quantity.
8. **Decoder saw only z.** Forcing all history through the 32-dim bottleneck
   wastes the LSTM summary. Decoder now takes [z, h].

## README / paper claims

9. Dilations: 8 layers give 1..128 (receptive field 511 months ~ 42.6 yr),
   not "1..512". Say receptive field, which is the meaningful number.
10. TSA (sunspot area) is promised but not implemented; it is also not SILSO
    data (it is the Greenwich/RGO-USAF-NOAA composite with a known 1976
    calibration discontinuity). Drop it from v1 to keep scope tight.
11. State the smoothing convention explicitly: causal 13-month inputs,
    centered 13-month truth.

## Repo hygiene (before anyone reviews it)

12. Fix seeds (done in walk_forward_eval.py); one command per figure.
13. Pin exact dependency versions (pip freeze > requirements.txt on the
    machine that produced the results).
14. Download the SILSO CSV once, commit the snapshot with its download date,
    and run with `--source`; cite SILSO v2.0 as they require. Verify the
    cycle-minimum dates in CYCLE_MINIMA against SILSO's cycle table.
15. Add a license (MIT is fine) so the code is citable and reusable.
16. Training currently lives inside the evaluation script; fine for now, but
    separate train/predict/plot before the paper.

## Next modeling step (the publishable part)

17. Precursor conditioning is stubbed and tested: `WaveNetVRNN(precursor_dim=k)`
    turns the latent prior into p(z | c) with KL computed against it. Feed c =
    [WSO polar field near minimum, aa-index minimum, rise-rate features] at
    each origin. The headline experiment is the ablation: N(0,I) prior vs
    p(z|c), same walk-forward protocol, compared on CRPS and amplitude error
    against climatology and published Cycle 25 forecasts.
