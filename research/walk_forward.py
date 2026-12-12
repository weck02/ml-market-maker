import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config import CFG
from ml.features import FEATURES
from ml.labeling import H_S
from ml.train_lgbm import build, make_model
from strategies.ml_maker import MLMaker
from strategies.static_maker import StaticMaker

H = 10
M = int(H_S * 1000 / CFG.snapshot_ms)
QCUT = 0.8
TIGHT = dict(min_half_bps=1.0, vol_k=8.0)


def simulate(df, strat, fee_bps=0.4, unit=1.0, max_pos=5.0):
    mid = df.mid.to_numpy()
    fmin = df.mid.rolling(H).min().shift(-H).to_numpy()
    fmax = df.mid.rolling(H).max().shift(-H).to_numpy()
    rows = df.to_dict("records")
    pos = cash = max_inv = 0.0
    q = f = 0
    mo = []
    fee = fee_bps / 1e4
    for i in range(0, len(rows) - M - 1, H):
        bid, ask = strat.quote(rows[i], pos)
        if bid is not None and pos < max_pos:
            q += 1
            if fmin[i] <= bid:
                f += 1
                pos += unit
                cash -= bid * unit * (1 + fee)
                mo.append((mid[i + M] - bid) / mid[i] * 1e4)
        if ask is not None and pos > -max_pos:
            q += 1
            if fmax[i] >= ask:
                f += 1
                pos -= unit
                cash += ask * unit * (1 - fee)
                mo.append((ask - mid[i + M]) / mid[i] * 1e4)
        max_inv = max(max_inv, abs(pos))
    return {"pnl": cash + pos * mid[-1], "fills": f, "fill_rate": f / max(q, 1),
            "markout_bps": float(np.mean(mo)) if mo else 0.0, "max_inv": max_inv}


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
            )
            for name, s in strats:
                out.append({"symbol": sym, "fold": k, "strategy": name, **simulate(ted, s)})
    if not out:
        return
    res = pd.DataFrame(out)
    print(res.groupby(["symbol", "strategy"]).mean(numeric_only=True))
    res.to_csv("research/walk_forward_results.csv", index=False)
