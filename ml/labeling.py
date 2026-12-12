from config import CFG


def add_labels(df):
    n = int(CFG.horizon_s * 1000 / CFG.snapshot_ms)
    half = CFG.toxic_spread_frac * (df.ask_px_0 - df.bid_px_0)
    fmin = df.mid.rolling(n).min().shift(-n)
    fmax = df.mid.rolling(n).max().shift(-n)
    df = df.copy()
    df["y_bid"] = (fmin < df.mid - half).astype(int)
    df["y_ask"] = (fmax > df.mid + half).astype(int)
    return df[fmin.notna()]
