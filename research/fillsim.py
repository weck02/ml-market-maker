import glob

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from config import CFG
from ml.features import FEATURES
from ml.labeling import H_S
from ml.train_lgbm import build, make_model
from strategies.ml_maker import MLMaker
from strategies.static_maker import StaticMaker

FLOW_FEATURES = [
    "li_flow_50", "li_flow_300", "bn_flow_10", "bn_flow_50", "bn_flow_300",
    "li_rate_50", "bn_rate_50", "flow_diff_50",
]
WARMUP = 300


def load_trades(venue, sym):
    files = sorted(glob.glob(f"{CFG.data_dir}/trades_{venue}_{sym}_*.parquet"))
    if not files:
        return None
    t = pd.concat([pd.read_parquet(f) for f in files]).sort_values("ts")
    return t.reset_index(drop=True)


def _cums(t):
    n = (t.px * t.sz).to_numpy()
    buy = np.where(t.aggr_buy.to_numpy(), n, 0.0)
    z = lambda x: np.concatenate([[0.0], np.cumsum(x)])
    return t.ts.to_numpy(), z(buy), z(n - buy)


def _window(c, ts, w):
    tts, cb, cs = c
    hi = np.searchsorted(tts, ts, side="right")
    lo = np.searchsorted(tts, ts - w * CFG.snapshot_ms, side="right")
    b, s = cb[hi] - cb[lo], cs[hi] - cs[lo]
    return (b - s) / (b + s + 1e-9), (hi - lo) / (w * CFG.snapshot_ms / 1000)


def add_flow(df, li_t, bi_t):
    df = df.copy()
    ts = df.ts.to_numpy()
    cl, cb = _cums(li_t), _cums(bi_t)
    for w in (50, 300):
        df[f"li_flow_{w}"], r = _window(cl, ts, w)
        if w == 50:
            df["li_rate_50"] = np.log1p(r)
    for w in (10, 50, 300):
        df[f"bn_flow_{w}"], r = _window(cb, ts, w)
        if w == 50:
            df["bn_rate_50"] = np.log1p(r)
    df["flow_diff_50"] = df.bn_flow_50 - df.li_flow_50
    start = max(li_t.ts.iloc[0], bi_t.ts.iloc[0]) + WARMUP * CFG.snapshot_ms
    df.loc[df.ts < start, FLOW_FEATURES] = np.nan
    return df


STEP = 10
M = int(H_S * 1000 / CFG.snapshot_ms)
QCUT = 0.8
TIGHT = dict(min_half_bps=1.0, vol_k=8.0)


def infer_tick(df):
    d = np.abs(np.diff(df.bid_px_0.to_numpy()))
    d = d[d > 1e-12]
    return float(d.min()) if len(d) else 1e-8


def _level(r, side, px, tol):
    for k in range(CFG.levels):
        if abs(r[f"{side}_px_{k}"] - px) <= tol:
            return r[f"{side}_sz_{k}"]
    return 0.0


def _fill(sig, px, sz, ts_tr, queue, qty):
    thr, at = sig
    if thr.any():
        return qty, ts_tr[np.argmax(thr)]
    if not at.any():
        return 0.0, 0
    cum = np.cumsum(sz[at])
    over = cum - queue
    if over[-1] <= 0:
        return 0.0, 0
    return min(qty, over[-1]), ts_tr[at][np.argmax(over > 0)]


def _rank_vs(cal, p):
    return np.searchsorted(np.sort(cal), p, side="right") / max(len(cal), 1)


def simulate_fill(df, trades, strat, lat_ms=200, queue_mult=1.0, order_usd=100.0,
                  fee_bps=0.4, max_pos_usd=500.0):
    ts, mid = df.ts.to_numpy(), df.mid.to_numpy()
    tts, tpx = trades.ts.to_numpy(), trades.px.to_numpy()
    tsz, tbuy = trades.sz.to_numpy(), trades.aggr_buy.to_numpy().astype(bool)
    rows = df.to_dict("records")
    n = len(rows)
    L = max(1, int(np.ceil(lat_ms / CFG.snapshot_ms)))
    W = STEP * CFG.snapshot_ms
    tick = infer_tick(df)
    tol = tick * 0.01
    fee = fee_bps / 1e4
    pos = cash = filled_usd = 0.0
    q = nfill = 0
    mo, wt = [], []
    max_inv = 0.0
    for i in range(0, n - M - L - STEP - 1, STEP):
        j = i + L
        pos_usd = pos * mid[j]
        arg = pos_usd / max_pos_usd * strat.max_pos
        bid, ask = strat.quote(rows[i], arg)
        lo = np.searchsorted(tts, ts[j], side="right")
        hi = np.searchsorted(tts, ts[j] + W, side="right")
        px, sz, bu, tt = tpx[lo:hi], tsz[lo:hi], tbuy[lo:hi], tts[lo:hi]
        qty = order_usd / mid[j]
        if bid is not None and pos_usd < max_pos_usd:
            q += 1
            b = np.floor(bid / tick + 1e-9) * tick
            if hi > lo and b < rows[j]["ask_px_0"] - tol:
                sell = ~bu
                sig = (sell & (px < b - tol), sell & (np.abs(px - b) <= tol))
                queue = queue_mult * _level(rows[j], "bid", b, tol)
                fq, tf = _fill(sig, px, sz, tt, queue, qty)
                if fq > 0:
                    k = min(int(np.searchsorted(ts, tf)) + M, n - 1)
                    pos += fq
                    cash -= b * fq * (1 + fee)
                    filled_usd += fq * b
                    nfill += 1
                    mo.append((mid[k] - b) / mid[j] * 1e4)
                    wt.append(fq * b)
        if ask is not None and pos_usd > -max_pos_usd:
            q += 1
            a = np.ceil(ask / tick - 1e-9) * tick
            if hi > lo and a > rows[j]["bid_px_0"] + tol:
                sig = (bu & (px > a + tol), bu & (np.abs(px - a) <= tol))
                queue = queue_mult * _level(rows[j], "ask", a, tol)
                fq, tf = _fill(sig, px, sz, tt, queue, qty)
                if fq > 0:
                    k = min(int(np.searchsorted(ts, tf)) + M, n - 1)
                    pos -= fq
                    cash += a * fq * (1 - fee)
                    filled_usd += fq * a
                    nfill += 1
                    mo.append((a - mid[k]) / mid[j] * 1e4)
                    wt.append(fq * a)
        max_inv = max(max_inv, abs(pos) * mid[j])
    pnl = cash + pos * mid[-1]
    return {
        "pnl_usd": pnl, "fills": nfill, "fill_rate": nfill / max(q, 1),
        "markout_bps": float(np.average(mo, weights=wt)) if mo else 0.0,
        "pnl_bps_traded": pnl / filled_usd * 1e4 if filled_usd else 0.0,
        "filled_usd": filled_usd, "max_inv_usd": max_inv,
    }


def build_flow(sym):
    df, li_t, bi_t = build(sym), load_trades("lighter", sym), load_trades("binance", sym)
    if df is None or li_t is None or bi_t is None:
        return None, None
    df = add_flow(df, li_t, bi_t).dropna(subset=FLOW_FEATURES).reset_index(drop=True)
    return df, li_t


def run(lat_ms=200, queue_mult=1.0):
    out = []
    sets = {"base": FEATURES, "flow": FEATURES + FLOW_FEATURES}
    for sym in CFG.symbols:
        df, li_t = build_flow(sym)
        if df is None or len(df) < 40 * M:
            print(sym, "kevés trade-adat, kihagyva")
            continue
        hours = (df.ts.iloc[-1] - df.ts.iloc[0]) / 3.6e6
        print(f"{sym}: {len(df)} sor, {hours:.1f} óra, {len(li_t)} lighter trade")
        for k, (tr, te) in enumerate(TimeSeriesSplit(4, gap=M).split(df)):
            cut = int(len(tr) * 0.8)
            fit, cal = df.iloc[tr[:cut - M]], df.iloc[tr[cut:]]
            ted0 = df.iloc[te]
            for fs, cols in sets.items():
                ted = ted0.copy()
                aucs = []
                for side in ("bid", "ask"):
                    m = make_model().fit(fit[cols], fit[f"y_{side}"])
                    p = m.predict_proba(ted[cols])[:, 1]
                    if ted[f"y_{side}"].nunique() > 1:
                        aucs.append(roc_auc_score(ted[f"y_{side}"], p))
                    pc = m.predict_proba(cal[cols])[:, 1]
                    ted[f"p_{side}"] = _rank_vs(pc, p)
                strats = (
                    ("static_tight", StaticMaker(**TIGHT)),
                    ("ml_tight", MLMaker(QCUT, **TIGHT)),
                    ("static", StaticMaker()),
                    ("ml", MLMaker(QCUT)),
                )
                for name, s in strats:
                    r = simulate_fill(ted, li_t, s, lat_ms, queue_mult)
                    out.append({"symbol": sym, "fold": k, "features": fs, "strategy": name,
                                "auc": float(np.mean(aucs)) if aucs else np.nan, **r})
    if not out:
        return
    res = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(res.groupby(["symbol", "features", "strategy"]).mean(numeric_only=True).drop(columns="fold").round(3))
    res.to_csv("research/fillsim_results.csv", index=False)


if __name__ == "__main__":
    run()
