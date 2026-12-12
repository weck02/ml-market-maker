import numpy as np
import pandas as pd

FEATURES = [
    "spread_bps", "spread_chg", "obi_1", "obi_5", "obi_10",
    "bid_slope", "ask_slope", "ret_10", "ret_50", "ret_300", "vol_100",
    "basis_bps", "basis_z",
]

EXTRA = [
    "obi_3", "depth_lr_5", "micro_dev_bps", "book_entropy",
    "d_obi_1", "d_obi_5", "rise_50", "rise_300", "move_rate_50", "move_rate_300",
]


def add_features(df, levels=10):
    df = df.copy()
    b = [f"bid_sz_{i}" for i in range(levels)]
    a = [f"ask_sz_{i}" for i in range(levels)]
    df["spread_bps"] = (df.ask_px_0 - df.bid_px_0) / df.mid * 1e4
    for k in (1, 3, 5, levels):
        bs, asz = df[b[:k]].sum(axis=1), df[a[:k]].sum(axis=1)
        df[f"obi_{k}"] = (bs - asz) / (bs + asz + 1e-12)
    b5, a5 = df[b[:5]].sum(axis=1), df[a[:5]].sum(axis=1)
    df["depth_lr_5"] = np.log((b5 + 1e-12) / (a5 + 1e-12))
    mp = (df.bid_px_0 * df.ask_sz_0 + df.ask_px_0 * df.bid_sz_0) / (df.bid_sz_0 + df.ask_sz_0 + 1e-12)
    df["micro_dev_bps"] = (mp - df.mid) / df.mid * 1e4
    sz = df[b + a].to_numpy()
    p = sz / (sz.sum(axis=1, keepdims=True) + 1e-12)
    df["book_entropy"] = -(p * np.log(p + 1e-12)).sum(axis=1)
    df["bid_slope"] = (df.bid_px_0 - df[f"bid_px_{levels - 1}"]) / df.mid * 1e4
    df["ask_slope"] = (df[f"ask_px_{levels - 1}"] - df.ask_px_0) / df.mid * 1e4
    for n in (10, 50, 300):
        df[f"ret_{n}"] = df.mid.pct_change(n) * 1e4
    df["vol_100"] = df.mid.pct_change().rolling(100).std() * 1e4
    df["d_obi_1"] = df.obi_1 - df.obi_1.shift(10)
    df["d_obi_5"] = df.obi_5 - df.obi_5.shift(10)
    df["spread_chg"] = df.spread_bps - df.spread_bps.rolling(100).mean()
    dm = df.mid.diff()
    up, dn = (dm > 0).astype(float), (dm < 0).astype(float)
    for n in (50, 300):
        su, sd = up.rolling(n).sum(), dn.rolling(n).sum()
        df[f"rise_{n}"] = (su / (su + sd).replace(0, np.nan)).fillna(0.5)
        df[f"move_rate_{n}"] = (su + sd) / n
    return df


def add_basis(li, bi):
    b = bi[["ts", "mid"]].rename(columns={"mid": "bn_mid"}).sort_values("ts")
    df = pd.merge_asof(li.sort_values("ts"), b, on="ts", tolerance=1000, direction="backward")
    df["basis_bps"] = (df.bn_mid - df.mid) / df.mid * 1e4
    r = df.basis_bps.rolling(600)
    df["basis_z"] = (df.basis_bps - r.mean()) / (r.std() + 1e-9)
    return df
