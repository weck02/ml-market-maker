import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config import CFG
from ml.features import FEATURES
from ml.labeling import H_S
from ml.train_lgbm import build, make_model
from strategies.adaptive_zero_fee_maker import AdaptiveZeroFeeMaker
from strategies.ml_maker import MLMaker
from strategies.ml_zero_fee_taker import MLZeroFeeTaker
from strategies.static_maker import StaticMaker

H = 10
M = int(H_S * 1000 / CFG.snapshot_ms)
TAKER_LAG = max(1, int(300 / CFG.snapshot_ms))
QCUT = 0.8
TIGHT = dict(min_half_bps=1.0, vol_k=8.0)


def simulate(
    df,
    strat,
    fee_bps=0.0,
    unit=1.0,
    max_pos=5.0,
    taker_slip_bps=0.5,
    queue_fill_prob=0.6,
    shallow_cross_bps=0.25,
):
    mid = df.mid.to_numpy()
    fmin = df.mid.rolling(H).min().shift(-H).to_numpy()
    fmax = df.mid.rolling(H).max().shift(-H).to_numpy()
    rows = df.to_dict("records")
    rng = np.random.default_rng(42)
    pos = cash = max_inv = 0.0
    q = f = taker_fills = 0
    mo = []
    fee = fee_bps / 1e4
    slip = taker_slip_bps / 1e4

    for i in range(0, len(rows) - M - TAKER_LAG - 1, H):
        res = strat.quote(rows[i], pos)
        if isinstance(res, dict):
            bid, ask = res["bid"], res["ask"]
            b_sz, a_sz = res.get("bid_size", unit), res.get("ask_size", unit)
            t_act, t_sz = res.get("taker_action"), res.get("taker_size", 0.0)
        else:
            bid, ask = res
            b_sz = a_sz = unit
            t_act, t_sz = None, 0.0

        if t_act == "SELL" and t_sz > 0 and pos > -max_pos:
            exec_px = mid[i + TAKER_LAG] * (1.0 - slip)
            sz = min(t_sz, max_pos + pos)
            pos -= sz
            cash += exec_px * sz * (1.0 - fee)
            taker_fills += 1
            mo.append((exec_px - mid[i + M]) / mid[i] * 1e4)
        elif t_act == "BUY" and t_sz > 0 and pos < max_pos:
            exec_px = mid[i + TAKER_LAG] * (1.0 + slip)
            sz = min(t_sz, max_pos - pos)
            pos += sz
            cash -= exec_px * sz * (1.0 + fee)
            taker_fills += 1
            mo.append((mid[i + M] - exec_px) / mid[i] * 1e4)

        # Szigorubb price-through + queue-valoszinuseg fill modell
        if bid is not None and pos < max_pos and b_sz > 0:
            q += 1
            if fmin[i] < bid:
                cross_bps = (bid - fmin[i]) / mid[i] * 1e4
                if cross_bps >= shallow_cross_bps or rng.random() < queue_fill_prob:
                    f += 1
                    sz = min(b_sz, max_pos - pos)
                    pos += sz
                    cash -= bid * sz * (1.0 + fee)
                    mo.append((mid[i + M] - bid) / mid[i] * 1e4)
        if ask is not None and pos > -max_pos and a_sz > 0:
            q += 1
            if fmax[i] > ask:
                cross_bps = (fmax[i] - ask) / mid[i] * 1e4
                if cross_bps >= shallow_cross_bps or rng.random() < queue_fill_prob:
                    f += 1
                    sz = min(a_sz, max_pos + pos)
                    pos -= sz
                    cash += ask * sz * (1.0 - fee)
                    mo.append((ask - mid[i + M]) / mid[i] * 1e4)
        max_inv = max(max_inv, abs(pos))

    return {
        "pnl": cash + pos * mid[-1],
        "fills": f,
        "taker_fills": taker_fills,
        "fill_rate": f / max(q, 1),
        "markout_bps": float(np.mean(mo)) if mo else 0.0,
        "max_inv": max_inv,
    }


def run():
    out = []
    for sym in CFG.symbols:
        df = build(sym)
        if df is None or len(df) < 20 * M:
            print(sym, "kevés adat, kihagyva")
            continue
        for k, (tr, te) in enumerate(TimeSeriesSplit(4, gap=M).split(df)):
            trd, ted = df.iloc[tr], df.iloc[te].copy()
            for side in ("bid", "ask"):
                m = make_model().fit(trd[FEATURES], trd[f"y_{side}"])
                p = m.predict_proba(ted[FEATURES])[:, 1]
                ted[f"p_{side}"] = pd.Series(p, index=ted.index).rank(pct=True).to_numpy()
            strats = (
                ("static", StaticMaker()),
                ("ml", MLMaker(QCUT)),
                ("static_tight", StaticMaker(**TIGHT)),
                ("ml_tight", MLMaker(QCUT, **TIGHT)),
                ("adaptive_zero_fee", AdaptiveZeroFeeMaker()),
                ("ml_taker", MLZeroFeeTaker()),
            )
            for name, s in strats:
                out.append({"symbol": sym, "fold": k, "strategy": name, **simulate(ted, s, fee_bps=0.0)})
    if not out:
        return
    res = pd.DataFrame(out)
    print(res.groupby(["symbol", "strategy"]).mean(numeric_only=True))
    res.to_csv("research/walk_forward_results.csv", index=False)
