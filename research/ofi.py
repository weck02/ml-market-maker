import numpy as np
import pandas as pd

from config import CFG
from research.fillsim import STEP, _fill, _level, build_flow, infer_tick

DISTS = (0.0, 1.0)
HORIZONS_S = (2, 10)
OFI_WIN = 10
DEPTH_WIN = 300
LAT_MS = 200


def add_ofi(df):
    b, a = df.bid_px_0.to_numpy(), df.ask_px_0.to_numpy()
    bq, aq = df.bid_sz_0.to_numpy(), df.ask_sz_0.to_numpy()
    pb, pa = np.roll(b, 1), np.roll(a, 1)
    pbq, paq = np.roll(bq, 1), np.roll(aq, 1)
    eb = np.where(b > pb, bq, np.where(b == pb, bq - pbq, -pbq))
    ea = np.where(a < pa, aq, np.where(a == pa, aq - paq, -paq))
    e = eb - ea
    e[0] = 0.0
    s = pd.Series(e).rolling(OFI_WIN, min_periods=OFI_WIN).sum()
    depth = pd.Series(bq + aq).rolling(DEPTH_WIN, min_periods=DEPTH_WIN // 3).mean()
    return (s / depth).to_numpy()


def collect(df, trades, ofi, dist, queue_mult=1.0, order_usd=100.0):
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
    out = []
    for i in range(DEPTH_WIN, n - max(hs.values()) - L - STEP - 1, STEP):
        if np.isnan(ofi[i]):
            continue
        j = i + L
        lo = np.searchsorted(tts, ts[j], side="right")
        hi = np.searchsorted(tts, ts[j] + W, side="right")
        px, sz, bu, tt = tpx[lo:hi], tsz[lo:hi], tbuy[lo:hi], tts[lo:hi]
        qty = order_usd / mid[j]
        for side in ("bid", "ask"):
            if side == "bid":
                p = np.floor(mid[i] * (1 - dist / 1e4) / tick + 1e-9) * tick
                ok = hi > lo and p < rows[j]["ask_px_0"] - tol
                m_ = ~bu
                sig = (m_ & (px < p - tol), m_ & (np.abs(px - p) <= tol))
                adj = ofi[i]
            else:
                p = np.ceil(mid[i] * (1 + dist / 1e4) / tick - 1e-9) * tick
                ok = hi > lo and p > rows[j]["bid_px_0"] + tol
                m_ = bu
                sig = (m_ & (px > p + tol), m_ & (np.abs(px - p) <= tol))
                adj = -ofi[i]
            if not ok:
                continue
            queue = queue_mult * _level(rows[j], side, p, tol)
            fq, tf = _fill(sig, px, sz, tt, queue, qty)
            if fq <= 0:
                continue
            k0 = int(np.searchsorted(ts, tf))
            r = {"adj_ofi": adj}
            for h, mh in hs.items():
                k = min(k0 + mh, n - 1)
                d = (mid[k] - p) if side == "bid" else (p - mid[k])
                r[f"mo_{h}s"] = d / mid[j] * 1e4
            out.append(r)
    return pd.DataFrame(out)


def run():
    res, cors = [], []
    for sym in CFG.symbols:
        df, li_t = build_flow(sym)
        if df is None or len(df) < 3000:
            print(sym, "kevés adat")
            continue
        ofi = add_ofi(df)
        mid = df.mid.to_numpy()
        for h in (1, 2):
            H = int(h * 1000 / CFG.snapshot_ms)
            fwd = np.full(len(df), np.nan)
            fwd[:-H] = (mid[H:] - mid[:-H]) / mid[:-H] * 1e4
            m = ~np.isnan(ofi) & ~np.isnan(fwd)
            cors.append({"symbol": sym, "h_s": h, "corr_ofi_fwd": np.corrcoef(ofi[m], fwd[m])[0, 1]})
        for dist in DISTS:
            f = collect(df, li_t, ofi, dist)
            if len(f) < 60:
                continue
            f["bucket"] = pd.qcut(f.adj_ofi, 3, labels=["adverz", "semleges", "kedvező"], duplicates="drop")
            for bk, g in f.groupby("bucket", observed=True):
                row = {"symbol": sym, "dist_bps": dist, "bucket": bk, "fills": len(g)}
                for h in HORIZONS_S:
                    c = f"mo_{h}s"
                    row[c] = g[c].mean()
                    row[f"se_{h}s"] = g[c].std() / np.sqrt(len(g))
                res.append(row)
    print(pd.DataFrame(cors).round(4).to_string(index=False))
    if res:
        t = pd.DataFrame(res)
        t.to_csv("research/ofi_results.csv", index=False)
        pd.set_option("display.width", 200)
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
