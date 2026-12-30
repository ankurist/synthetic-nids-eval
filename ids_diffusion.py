"""TabDDPM generator for the per-class protocol.

Uses the diffusion core (Gaussian + multinomial diffusion, MLP denoiser) released by the
TabDDPM authors (Kotelnikov et al., ICML 2023; MIT licence, see vendor/). Preprocessing and
training follow the authors' pipeline (ordinal codes for categorical columns, AdamW with a
linearly decaying learning rate), except that numeric columns use a mid-rank Gaussian quantile
transform, which handles the heavily tied values of flow features.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
from tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion  # noqa: E402
from tab_ddpm.modules import MLPDiffusion  # noqa: E402

class ClippedDiffusion(GaussianMultinomialDiffusion):
    """Standard x0 clipping: the predicted clean sample is kept inside each column's range (in the
    transformed space) at every reverse step, so small noise-prediction errors cannot blow up."""

    lo = hi = None

    def _predict_xstart_from_eps(self, x_t, t, eps):
        x0 = super()._predict_xstart_from_eps(x_t, t, eps)
        return x0 if self.lo is None else torch.max(torch.min(x0, self.hi), self.lo)


DEFAULT = dict(steps=3000, lr=1e-3, d_layers=[256, 256, 256], batch_size=512, timesteps=100)


def gen_ddpm(X: pd.DataFrame, n: int, seed: int, num: list[str], cat: list[str], **hp) -> pd.DataFrame:
    hp = {**DEFAULT, **hp}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    const = {c: X[c].iloc[0] for c in num + cat if X[c].nunique() == 1}
    num_f = [c for c in num if c not in const]
    cat_f = [c for c in cat if c not in const]
    m = len(X)

    srt = {}
    parts = []
    if num_f:
        # Mid-rank Gaussian quantile transform. The authors' sklearn quantile transform sends values
        # tied at a column's minimum or maximum to +/-5.2; flow features are so tie-heavy that this
        # covered most values and made the reverse process diverge.
        Z = []
        for c in num_f:
            v = X[c].to_numpy("float64")
            srt[c] = np.sort(v)
            Z.append(stats.norm.ppf(stats.rankdata(v) / (m + 1)))
        parts.append(np.column_stack(Z).astype("float32"))
    levels, K = {}, []
    for c in cat_f:
        codes, uniq = pd.factorize(X[c].astype(str))
        levels[c] = np.asarray(uniq)
        K.append(len(uniq))
        parts.append(codes[:, None].astype("float32"))
    data = torch.from_numpy(np.hstack(parts))
    K_arr = np.array(K) if K else np.array([0])

    d_in = len(num_f) + int(K_arr.sum())
    net = MLPDiffusion(
        d_in=d_in, num_classes=0, is_y_cond=False, rtdl_params=dict(d_layers=list(hp["d_layers"]), dropout=0.0)
    )
    diff = ClippedDiffusion(
        num_classes=K_arr,
        num_numerical_features=len(num_f),
        denoise_fn=net,
        num_timesteps=int(hp["timesteps"]),
        gaussian_loss_type="mse",
        scheduler="cosine",
        device=torch.device("cpu"),
    )
    diff.train()
    opt = torch.optim.AdamW(diff.parameters(), lr=hp["lr"], weight_decay=0.0)
    bs = int(min(hp["batch_size"], m))
    steps = int(hp["steps"])
    for step in range(steps):
        idx = torch.from_numpy(rng.integers(0, m, bs))
        opt.zero_grad()
        loss_multi, loss_gauss = diff.mixed_loss(data[idx], {"y": torch.zeros(bs).long()})
        (loss_multi + loss_gauss).backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] = hp["lr"] * (1 - step / steps)

    diff.eval()
    if num_f:
        diff.lo = data[:, : len(num_f)].amin(0)
        diff.hi = data[:, : len(num_f)].amax(0)
    with contextlib.redirect_stdout(io.StringIO()):  # the released sampler prints every timestep
        S, _ = diff.sample_all(n, batch_size=min(n, 4096), y_dist=torch.tensor([1.0]))
    S = S.numpy()
    out = pd.DataFrame(index=range(n))
    if num_f:
        U = stats.norm.cdf(S[:, : len(num_f)].astype("float64"))
        for j, c in enumerate(num_f):
            v = np.quantile(srt[c], U[:, j])
            # authors' post-processing: snap low-cardinality integer columns to observed values
            u = np.unique(X[c].to_numpy("float64"))
            if len(u) <= 32 and np.all(u == np.round(u)):
                v = u[np.abs(v[:, None] - u[None, :]).argmin(axis=1)]
            out[c] = v
    for j, c in enumerate(cat_f):
        codes = np.clip(np.round(S[:, len(num_f) + j]).astype(int), 0, len(levels[c]) - 1)
        out[c] = levels[c][codes]
    for c, v in const.items():
        out[c] = v
    return out
