"""Regional LSTM for daily nitrate (after Kratzert et al., 2019).

Each prediction sees the last `seq_length` days of discharge and weather together with the basin
attributes, and predicts the nitrate concentration of the last day. Sites cover different periods,
so all are placed on one calendar; windows that contain a missing input are not used.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from river_nitrate import metrics

log = logging.getLogger(__name__)
DYNAMIC = ["logq", "prcp_mm", "tmax_c", "tmin_c", "doy_sin", "doy_cos"]


def dynamic_inputs(df: pd.DataFrame) -> pd.DataFrame:
    doy = df.index.day_of_year
    return pd.DataFrame({
        "logq": np.log(df["q_m3s"].where(df["q_m3s"] > 0)), "prcp_mm": df["prcp_mm"],
        "tmax_c": df["tmax_c"], "tmin_c": df["tmin_c"],
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    }, index=df.index)


class LSTMModel(nn.Module):
    def __init__(self, n_inputs: int, hidden_size: int, dropout: float, initial_forget_bias: float = 3.0):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)
        with torch.no_grad():   # a positive forget-gate bias helps keep long memory early in training
            h = hidden_size
            self.lstm.bias_hh_l0[h:2 * h] = initial_forget_bias
            self.lstm.bias_ih_l0[h:2 * h] = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1])).squeeze(-1)


class SiteArrays:
    """All sites on one calendar, as tensors on the training device.

    x: (n_sites, n_days, n_inputs) normalised inputs (NaN replaced by 0, see `valid`)
    y: (n_sites, n_days) normalised nitrate, NaN where missing
    valid: (n_sites, n_days) True where the window ending that day has no missing input
    """

    def __init__(self, frames: dict[str, pd.DataFrame], static: pd.DataFrame, stats: dict, seq_len: int,
                 device: str):
        self.sites = list(frames)
        start = min(f.index[0] for f in frames.values())
        end = max(f.index[-1] for f in frames.values())
        self.dates = pd.date_range(start, end, freq="D")
        self.seq_len = seq_len
        xs, ys, valid = [], [], []
        for site, df in frames.items():
            dyn = dynamic_inputs(df).reindex(self.dates)
            dyn = (dyn - stats["dyn_mean"]) / stats["dyn_std"]
            stat = (static.loc[site] - stats["static_mean"]) / stats["static_std"]
            x = np.concatenate([dyn.to_numpy(np.float32),
                                np.repeat(stat.to_numpy(np.float32)[None, :], len(self.dates), axis=0)], axis=1)
            bad = np.isnan(x).any(axis=1)
            run = np.convolve(bad.astype(int), np.ones(seq_len, int))[:len(bad)]   # missing days in window
            ok = (run == 0) & (np.arange(len(bad)) >= seq_len - 1)
            xs.append(np.nan_to_num(x))
            ys.append(((df["no3_mgl"].reindex(self.dates) - stats["y_mean"]) / stats["y_std"]).to_numpy(np.float32))
            valid.append(ok)
        self.x = torch.tensor(np.stack(xs), device=device)
        self.y = torch.tensor(np.stack(ys), device=device)
        self.valid = np.stack(valid)
        self.n_inputs = self.x.shape[-1]

    def pairs(self, site_days: pd.DataFrame) -> torch.Tensor:
        """(site index, day index) of the given site-date rows that have a valid window."""
        s = site_days.site.map({k: i for i, k in enumerate(self.sites)}).to_numpy()
        d = self.dates.get_indexer(site_days.date)
        keep = (s >= 0) & (d >= 0)
        s, d = s[keep], d[keep]
        keep = self.valid[s, d]
        return torch.tensor(np.stack([s[keep], d[keep]], axis=1), device=self.x.device)

    def windows(self, pairs: torch.Tensor) -> torch.Tensor:
        offsets = torch.arange(-self.seq_len + 1, 1, device=self.x.device)
        return self.x[pairs[:, 0, None], pairs[:, 1, None] + offsets]


def fit_stats(frames: dict[str, pd.DataFrame], static: pd.DataFrame, train_days: pd.DataFrame) -> dict:
    """Scaling statistics from the training rows (dynamic inputs, target) and the training sites."""
    dyn = pd.concat([dynamic_inputs(frames[s]).loc[g.date] for s, g in train_days.groupby("site")])
    y = pd.concat([frames[s]["no3_mgl"].loc[g.date] for s, g in train_days.groupby("site")])
    st = static.loc[train_days.site.unique()]
    return {"dyn_mean": dyn.mean(), "dyn_std": dyn.std(), "y_mean": float(y.mean()), "y_std": float(y.std()),
            "static_mean": st.mean(), "static_std": st.std().replace(0, 1)}


@torch.no_grad()
def predict(model: nn.Module, data: SiteArrays, pairs: torch.Tensor, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    out = [model(data.windows(pairs[i:i + batch_size])) for i in range(0, len(pairs), batch_size)]
    return torch.cat(out).cpu().numpy() if out else np.array([])


def median_nse(model, data: SiteArrays, pairs: torch.Tensor) -> float:
    pred = predict(model, data, pairs)
    obs = data.y[pairs[:, 0], pairs[:, 1]].cpu().numpy()
    site = pairs[:, 0].cpu().numpy()
    scores = [metrics.nse(obs[site == s], pred[site == s]) for s in np.unique(site)]
    return float(np.nanmedian(scores))


def train(seed: int, cfg: dict, data: SiteArrays, train_pairs: torch.Tensor, val_pairs: torch.Tensor):
    """Train one network; returns the weights of the epoch with the best validation median NSE.

    Loss: squared error weighted by 1 / (site std + 0.1)^2 (the NSE* loss of Kratzert et al., 2019),
    so that sites with little variation are not ignored.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LSTMModel(data.n_inputs, cfg["hidden_size"], cfg["dropout"], cfg["initial_forget_bias"]).to(cfg["device"])
    optimizer = torch.optim.Adam(model.parameters())
    y_train = data.y[train_pairs[:, 0], train_pairs[:, 1]]
    site_std = torch.ones(len(data.sites), device=data.x.device)
    for s in torch.unique(train_pairs[:, 0]):
        site_std[s] = y_train[train_pairs[:, 0] == s].std()

    best = (-np.inf, None, 0)
    for epoch in range(cfg["epochs"]):
        lr = [v for k, v in sorted(cfg["learning_rate"].items()) if epoch >= int(k)][-1]
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        order = torch.tensor(rng.permutation(len(train_pairs)), device=train_pairs.device)
        losses, t0 = [], time.time()
        for i in range(0, len(order), cfg["batch_size"]):
            pairs = train_pairs[order[i:i + cfg["batch_size"]]]
            pred = model(data.windows(pairs))
            target = data.y[pairs[:, 0], pairs[:, 1]]
            loss = torch.mean((pred - target) ** 2 / (site_std[pairs[:, 0]] + 0.1) ** 2)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"])
            optimizer.step()
            losses.append(loss.item())
        score = median_nse(model, data, val_pairs)
        log.info("seed %d epoch %2d  loss %.4f  val median NSE %.3f  (%.0fs)", seed, epoch + 1,
                 np.mean(losses), score, time.time() - t0)
        if score > best[0]:
            best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch + 1)
    model.load_state_dict(best[1])
    return model, best[2]
