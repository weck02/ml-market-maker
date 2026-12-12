import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.model_selection import TimeSeriesSplit

from config import CFG
from ml.features import FEATURES
from research.fillsim import FLOW_FEATURES, M, STEP, _fill, _level, build_flow, infer_tick

DISTS = (0.5, 1.0, 2.0)
QS = (0.0, 0.5, 0.7)
FEE_BPS = 0.0
LAT_MS = 200


def make_reg():
    return lgb.LGBMRegressor(n_estimators=120, learning_rate=0.03, num_leaves=8,
                             min_child_samples=20, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, verbose=-1)


def make_samples(df, trades, dist, queue_mult=1.0, order_usd=100.0):
    ts, mid = df.ts.to_numpy(), df.mid.to_numpy()
    tts, tpx = trades.ts.to_numpy(), trades.px.to_numpy()
    tsz, tbuy = trades.sz.to_numpy(), trades.aggr_buy.to_numpy().astype(bool)
    rows = df.to_dict("records")
    n = len(rows)
    L = max(1, int(np.ceil(LAT_MS / CFG.snapshot_ms)))
    W = STEP * CFG.snapshot_ms
    tick = infer_tick(df)
    tol = tick * 0.01
    out = []
    for i in range(0, n - M - L - STEP - 1, STEP):
        j = i + L
        lo = np.searchsorted(tts, ts[j], side="right")
        hi = np.searchsorted(tts, ts[j] + W, side="right")
        px, sz, bu, tt = tpx[lo:hi], tsz[lo:hi], tbuy[lo:hi], tts[lo:hi]
        qty = order_usd / mid[j]
        for side in ("bid", "ask"):
            filled, mo, usd = 0, 0.0, 0.0
            if side == "bid":
                p = np.floor(mid[i] * (1 - dist / 1e4) / tick + 1e-9) * tick
                ok = hi > lo and p < rows[j]["ask_px_0"] - tol
                m_ = ~bu
            else:
                p = np.ceil(mid[i] * (1 + dist / 1e4) / tick - 1e-9) * tick
                ok = hi > lo and p > rows[j]["bid_px_0"] + tol
                m_ = bu
            if ok:
                if side == "bid":
                    sig = (m_ & (px < p - tol), m_ & (np.abs(px - p) <= tol))
                else:
                    sig = (m_ & (px > p + tol), m_ & (np.abs(px - p) <= tol))
                queue = queue_mult * _level(rows[j], side, p, tol)
                fq, tf = _fill(sig, px, sz, tt, queue, qty)
                if fq > 0:
                    k = min(int(np.searchsorted(ts, tf)) + M, n - 1)
                    d = (mid[k] - p) if side == "bid" else (p - mid[k])
                    filled, mo, usd = 1, d / mid[j] * 1e4 - FEE_BPS, fq * p
            out.append((i, side, filled, mo, usd))
    return pd.DataFrame(out, columns=["i", "side", "filled", "net_bps", "usd"])


def evaluate(S, taken):
    f = S[taken & (S.filled == 1)]
    usd = f.usd.sum()
    return {
        "quotes": int(taken.sum()), "fills": len(f), "filled_usd": usd,
        "pnl_usd": float((f.net_bps * f.usd).sum() / 1e4),
        "net_bps": float((f.net_bps * f.usd).sum() / usd) if usd else 0.0,
    }


def run(queue_mult=1.0):
    out = []
    sets = {"base": FEATURES, "flow": FEATURES + FLOW_FEATURES}
    G = M + STEP + max(1, int(np.ceil(LAT_MS / CFG.snapshot_ms)))
    for sym in CFG.symbols:
        df, li_t = build_flow(sym)
        if df is None or len(df) < 40 * M:
            print(sym, "kevés trade-adat, kihagyva")
            continue
        print(f"{sym}: {len(df)} sor, {(df.ts.iloc[-1] - df.ts.iloc[0]) / 3.6e6:.1f} óra", flush=True)
        for dist in DISTS:
            S = make_samples(df, li_t, dist, queue_mult)
            for k, (tr, te) in enumerate(TimeSeriesSplit(4, gap=M).split(df)):
                cut = int(len(tr) * 0.8)
                fit_hi, cal_lo, cal_hi = tr[cut - 1] - G, tr[cut], tr[-1] - G
                for fs, cols in sets.items():
                    for side in ("bid", "ask"):
                        Ss = S[S.side == side]
                        fit = Ss[(Ss.i <= fit_hi) & (Ss.filled == 1)]
                        cal = Ss[(Ss.i >= cal_lo) & (Ss.i <= cal_hi) & (Ss.filled == 1)]
                        tes = Ss[Ss.i.isin(te)]
                        if len(fit) < 30 or len(cal) < 10 or tes.empty:
                            continue
                        m = make_reg().fit(df.loc[fit.i, cols], fit.net_bps)
                        pc = m.predict(df.loc[cal.i, cols])
                        pt = m.predict(df.loc[tes.i, cols])
                        ff = tes.filled.to_numpy() == 1
                        rho = spearmanr(pt[ff], tes.net_bps.to_numpy()[ff])[0] if ff.sum() > 5 else np.nan
                        for q in QS:
                            thr = -np.inf if q == 0 else np.quantile(pc, q)
                            r = evaluate(tes, pt >= thr)
                            out.append({"symbol": sym, "dist_bps": dist, "features": fs, "side": side,
                                        "q": q, "fold": k, "rho": rho, **r})
    if not out:
        return
    res = pd.DataFrame(out)
    res.to_csv("research/fillcond_results.csv", index=False)
    g = res.groupby(["symbol", "dist_bps", "features", "q"])
    t = g[["quotes", "fills", "filled_usd", "pnl_usd"]].sum()
    t["net_bps"] = (t.pnl_usd / t.filled_usd * 1e4).where(t.filled_usd > 0, 0.0)
    t["rho"] = g.rho.mean()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(t.round(3))


if __name__ == "__main__":
    run()
