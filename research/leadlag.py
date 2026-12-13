import numpy as np
import pandas as pd

from config import CFG
from research.fillsim import STEP, build_flow, load_trades

HORIZONS_S = (0.3, 1, 2, 5, 10)
TAKER_LAT_MS = 300
BASE_WIN = 3000
PCTS = (0.90, 0.95, 0.99)


def rows(ms):
    return max(1, int(round(ms / CFG.snapshot_ms)))


def signal(df, bi_t):
    tts, tpx = bi_t.ts.to_numpy(), bi_t.px.to_numpy()
    idx = np.searchsorted(tts, df.ts.to_numpy(), side="right") - 1
    ok = idx >= 0
    bn = np.where(ok, tpx[np.clip(idx, 0, None)], np.nan)
    gap = (bn - df.mid.to_numpy()) / df.mid.to_numpy() * 1e4
    g = pd.Series(gap)
    base = g.rolling(BASE_WIN, min_periods=BASE_WIN // 3).median()
    return (g - base).to_numpy()


def analyse(sym):
    df, _ = build_flow(sym)
    if df is None or len(df) < 3000:
        print(sym, "kevés adat")
        return []
    bi_t = load_trades("binance", sym)
    s = signal(df, bi_t)
    mid = df.mid.to_numpy()
    bid, ask = df.bid_px_0.to_numpy(), df.ask_px_0.to_numpy()
    L = rows(TAKER_LAT_MS)
    n = len(df)
    out = []
    for h in HORIZONS_S:
        H = rows(h * 1000)
        idx = np.arange(BASE_WIN, n - H - L - 1, STEP)
        sg = s[idx]
        m = ~np.isnan(sg)
        idx, sg = idx[m], sg[m]
        fwd = (mid[idx + H] - mid[idx]) / mid[idx] * 1e4
        corr = np.corrcoef(sg, fwd)[0, 1]
        slope = np.polyfit(sg, fwd, 1)[0]
        out.append({"symbol": sym, "h_s": h, "pct": "all", "n": len(idx), "corr": corr,
                    "slope": slope, "fwd_bps": np.nan, "taker_bps": np.nan, "se": np.nan})
        for p in PCTS:
            thr = np.quantile(np.abs(sg), p)
            sel = np.abs(sg) >= thr
            i0, d = idx[sel], np.sign(sg[sel])
            j = i0 + L
            k = j + H
            f = d * (mid[i0 + H] - mid[i0]) / mid[i0] * 1e4
            buy = (bid[k] - ask[j]) / mid[j] * 1e4
            sell = (bid[j] - ask[k]) / mid[j] * 1e4
            t = np.where(d > 0, buy, sell)
            out.append({"symbol": sym, "h_s": h, "pct": f"top{int(round((1 - p) * 100))}%",
                        "n": int(sel.sum()), "corr": np.nan, "slope": np.nan,
                        "fwd_bps": f.mean(), "taker_bps": t.mean(),
                        "se": t.std() / np.sqrt(max(len(t), 1))})
    return out


def run():
    res = []
    for sym in CFG.symbols:
        print(sym, flush=True)
        res += analyse(sym)
    if not res:
        return
    t = pd.DataFrame(res)
    t.to_csv("research/leadlag_results.csv", index=False)
    pd.set_option("display.width", 200)
    print("== korreláció / meredekség (jel -> jövőbeli Lighter mid hozam)")
    print(t[t.pct == "all"][["symbol", "h_s", "n", "corr", "slope"]].round(4).to_string(index=False))
    print("== taker PnL (300 ms késleltetés, spread-et fizető be- és kilépés), bps")
    print(t[t.pct != "all"][["symbol", "h_s", "pct", "n", "fwd_bps", "taker_bps", "se"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
