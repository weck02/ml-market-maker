import numpy as np
import pandas as pd

from config import CFG
from research.fillsim import STEP, _fill, _level, build_flow, infer_tick

DISTS = (0.0, 0.5, 1.0, 2.0)
HORIZONS_S = (2, 5, 10, 30)
LAT_MS = 200


def collect(df, trades, dist, queue_mult=1.0, order_usd=100.0):
    ts, mid = df.ts.to_numpy(), df.mid.to_numpy()
    tts, tpx = trades.ts.to_numpy(), trades.px.to_numpy()
    tsz, tbuy = trades.sz.to_numpy(), trades.aggr_buy.to_numpy().astype(bool)
    rows = df.to_dict("records")
    n = len(rows)
    hs = {h: int(h * 1000 / CFG.snapshot_ms) for h in HORIZONS_S}
    L = max(1, int(np.ceil(LAT_MS / CFG.snapshot_ms)))
    W = STEP * CFG.snapshot_ms
    tick = infer_tick(df)
    tol = tick * 0.01
    out, quotes = [], 0
    for i in range(0, n - max(hs.values()) - L - STEP - 1, STEP):
        j = i + L
        lo = np.searchsorted(tts, ts[j], side="right")
        hi = np.searchsorted(tts, ts[j] + W, side="right")
        px, sz, bu, tt = tpx[lo:hi], tsz[lo:hi], tbuy[lo:hi], tts[lo:hi]
        qty = order_usd / mid[j]
        for side in ("bid", "ask"):
            quotes += 1
            if side == "bid":
                p = np.floor(mid[i] * (1 - dist / 1e4) / tick + 1e-9) * tick
                ok = hi > lo and p < rows[j]["ask_px_0"] - tol
                m_ = ~bu
                sig = (m_ & (px < p - tol), m_ & (np.abs(px - p) <= tol))
            else:
                p = np.ceil(mid[i] * (1 + dist / 1e4) / tick - 1e-9) * tick
                ok = hi > lo and p > rows[j]["bid_px_0"] + tol
                m_ = bu
                sig = (m_ & (px > p + tol), m_ & (np.abs(px - p) <= tol))
            if not ok:
                continue
            queue = queue_mult * _level(rows[j], side, p, tol)
            fq, tf = _fill(sig, px, sz, tt, queue, qty)
            if fq <= 0:
                continue
            k0 = int(np.searchsorted(ts, tf))
            r = {"side": side}
            for h, mh in hs.items():
                k = min(k0 + mh, n - 1)
                d = (mid[k] - p) if side == "bid" else (p - mid[k])
                r[f"mo_{h}s"] = d / mid[j] * 1e4
            out.append(r)
    return pd.DataFrame(out), quotes


def run(queue_mult=1.0):
    res = []
    for sym in CFG.symbols:
        df, li_t = build_flow(sym)
        if df is None or len(df) < 3000:
            print(sym, "kevés adat, kihagyva")
            continue
        print(f"{sym}: {len(df)} sor, {(df.ts.iloc[-1] - df.ts.iloc[0]) / 3.6e6:.1f} óra", flush=True)
        for dist in DISTS:
            f, q = collect(df, li_t, dist, queue_mult)
            row = {"symbol": sym, "dist_bps": dist, "fills": len(f), "fill_rate": len(f) / max(q, 1)}
            for h in HORIZONS_S:
                c = f"mo_{h}s"
                row[c] = f[c].mean() if len(f) else np.nan
                row[f"se_{h}s"] = f[c].std() / np.sqrt(len(f)) if len(f) > 1 else np.nan
            res.append(row)
    if not res:
        return
    t = pd.DataFrame(res)
    t.to_csv("research/horizons_results.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
