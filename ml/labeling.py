from config import CFG

H_S = 2.0
COST_BPS = 1.0


def add_labels(df, h_s=H_S, cost_bps=COST_BPS):
    n = max(1, int(h_s * 1000 / CFG.snapshot_ms))
    fut = df.mid.shift(-n)
    df = df.copy()
    df["mo_bid"] = (fut - df.bid_px_0) / df.mid * 1e4
    df["mo_ask"] = (df.ask_px_0 - fut) / df.mid * 1e4
    df["y_bid"] = (df.mo_bid < -cost_bps).astype(int)
    df["y_ask"] = (df.mo_ask < -cost_bps).astype(int)
    return df[fut.notna()]
