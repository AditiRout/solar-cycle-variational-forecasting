"""
WaveNet feature extractor + variational latent forecaster, corrected.

Fixes relative to the original version:
  1. Convolutions are now genuinely causal: left-only padding of
     (kernel_size - 1) * dilation, trimmed on the right. The symmetric
     padding used before let every layer see `dilation` steps into the
     future, contradicting the README's causality claim.
  2. The decoder's log-variance is clamped INSIDE forward(), so the same
     bounded quantity is used in training and evaluation. (Before, the clamp
     was applied in the training loop to a tensor the loss never used.)
  3. elbo_loss() now trains the variance head with the heteroscedastic
     Gaussian negative log-likelihood. MSE alone left pred_logvar with no
     gradient: the "uncertainty" was untrained noise.
  4. Optional precursor conditioning: pass `precursor_dim > 0` and feed a
     feature vector c (e.g. polar field at minimum, aa-index minimum) to
     forward(x, c). The latent prior becomes p(z | c) = N(mu_p(c),
     sigma_p(c)) instead of N(0, I), and the KL term is computed against it.
     This is the slot where the solar-physics precursors enter the model.

Receptive field: 8 layers of kernel-3 dilated convs (dilations 1..128) give
1 + 2 * (2^8 - 1) = 511 months, ~42.6 years - essentially the whole 528-month
input. State it this way in the paper (the old README's "dilations up to 512"
did not match num_layers=8).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGVAR_MIN, LOGVAR_MAX = -8.0, 2.0


class CausalConv1d(nn.Module):
    """Conv1d that pads only on the left, so output[t] depends on
    input[<= t]."""

    def __init__(self, channels, kernel_size, dilation):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size,
                              dilation=dilation)

    def forward(self, x):                      # x: (batch, channels, time)
        x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class WaveNetFeatureExtractor(nn.Module):
    def __init__(self, in_channels=1, residual_channels=64, num_layers=8):
        super().__init__()
        self.conv_in = nn.Conv1d(in_channels, residual_channels, kernel_size=1)
        self.dilated_layers = nn.ModuleList(
            CausalConv1d(residual_channels, kernel_size=3, dilation=2 ** i)
            for i in range(num_layers)
        )

    def forward(self, x):                      # x: (batch, time, channels)
        x = self.conv_in(x.transpose(1, 2))
        for layer in self.dilated_layers:
            x = F.relu(layer(x)) + x           # residual connection
        return x.transpose(1, 2)               # (batch, time, channels)


class WaveNetVRNN(nn.Module):
    def __init__(self, input_dim=1, latent_dim=32, hidden_dim=128,
                 forecast_len=132, precursor_dim=0):
        super().__init__()
        self.forecast_len = forecast_len
        self.precursor_dim = precursor_dim

        self.feature_extractor = WaveNetFeatureExtractor(in_channels=input_dim)
        self.lstm = nn.LSTM(64, hidden_dim, batch_first=True)

        # Precursor features must reach the forecast DIRECTLY: a conditional
        # prior alone only touches the KL term during training, so at
        # inference (z ~ q(z|x)) the features would have no path to the
        # output. c is embedded and concatenated into both the posterior
        # head and the decoder.
        cdim = 16 if precursor_dim > 0 else 0
        if precursor_dim > 0:
            self.c_embed = nn.Sequential(
                nn.Linear(precursor_dim, 16), nn.ReLU(),
            )
            self.prior_net = nn.Sequential(
                nn.Linear(precursor_dim, 64), nn.ReLU(),
                nn.Linear(64, 2 * latent_dim),
            )

        # Approximate posterior q(z | x, c)
        self.fc_mu = nn.Linear(hidden_dim + cdim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim + cdim, latent_dim)

        # Decoder sees the sampled z, the deterministic history summary h,
        # and the precursor embedding; z alone would force everything
        # through the bottleneck.
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim + cdim, 128),
            nn.ReLU(),
            nn.Linear(128, forecast_len * 2),  # per-month mean and logvar
        )

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x, c=None):
        features = self.feature_extractor(x)
        _, (h_n, _) = self.lstm(features)
        h = h_n[-1]

        if self.precursor_dim > 0:
            if c is None:
                raise ValueError("precursor_dim > 0 but no features passed.")
            h = torch.cat([h, self.c_embed(c)], dim=-1)

        z_mu = self.fc_mu(h)
        z_logvar = torch.clamp(self.fc_logvar(h), LOGVAR_MIN, LOGVAR_MAX)
        z = self.reparameterize(z_mu, z_logvar)

        if self.precursor_dim > 0:
            prior = self.prior_net(c)
            p_mu, p_logvar = prior.chunk(2, dim=-1)
            p_logvar = torch.clamp(p_logvar, LOGVAR_MIN, LOGVAR_MAX)
        else:
            p_mu = torch.zeros_like(z_mu)
            p_logvar = torch.zeros_like(z_logvar)

        decoded = self.decoder(torch.cat([z, h], dim=-1))
        pred_mu = decoded[:, : self.forecast_len].unsqueeze(-1)
        pred_logvar = torch.clamp(
            decoded[:, self.forecast_len:], LOGVAR_MIN, LOGVAR_MAX
        ).unsqueeze(-1)

        return pred_mu, pred_logvar, (z_mu, z_logvar), (p_mu, p_logvar)


def elbo_loss(pred_mu, pred_logvar, target, q_params, p_params, beta=0.001):
    """Negative ELBO with a learned observation variance.

    Reconstruction term: per-month heteroscedastic Gaussian NLL,
        0.5 * (log sigma^2 + (y - mu)^2 / sigma^2)  (+ const),
    which trains pred_logvar. Under-confidence and over-confidence are both
    penalized, so interval width is learned, not hand-tuned.

    KL term: KL( q(z|x) || p(z) ) in closed form between diagonal Gaussians;
    p(z) is N(0, I) or the precursor-conditional prior.
    """
    nll = 0.5 * torch.mean(
        pred_logvar + (target - pred_mu) ** 2 / pred_logvar.exp()
    ) + 0.5 * math.log(2 * math.pi)

    (q_mu, q_logvar), (p_mu, p_logvar) = q_params, p_params
    kl = 0.5 * (
        p_logvar - q_logvar
        + (q_logvar.exp() + (q_mu - p_mu) ** 2) / p_logvar.exp()
        - 1.0
    )
    kl = kl.sum(dim=-1).mean()

    return nll + beta * kl, nll, kl
