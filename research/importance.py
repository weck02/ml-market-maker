import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from config import CFG
from ml.features import FEATURES
from ml.train_lgbm import build, make_model

GAP = 600
GROUPS = {
    "slope": ["bid_slope", "ask_slope"],
    "vol_ret": ["vol_100", "ret_10", "ret_50", "ret_300"],
    "activity": ["move_rate_50", "move_rate_300", "rise_50", "rise_300"],
    "book_imb": ["obi_1", "obi_3", "obi_5", "obi_10", "depth_lr_5", "micro_dev_bps", "d_obi_1", "d_obi_5"],
    "spread": ["spread_bps", "spread_chg"],
    "entropy": ["book_entropy"],
    "basis": ["basis_bps", "basis_z"],
}


def mk():
    return make_model().set_params(n_estimators=150, n_jobs=2)


def run():
    rng = np.random.default_rng(0)
    rows = []
    for sym in CFG.symbols:
        df = build(sym)
        if df is None:
            continue
        X = df[FEATURES]
        for side in ("bid", "ask"):
            y = df[f"y_{side}"].to_numpy()
            for k, (tr, te) in enumerate(TimeSeriesSplit(5, gap=GAP).split(X)):
                m = mk().fit(X.iloc[tr], y[tr])
                Xt, yt = X.iloc[te], y[te]
                base = roc_auc_score(yt, m.predict_proba(Xt)[:, 1])
                for f in FEATURES:
                    Xp = Xt.copy()
                    Xp[f] = rng.permutation(Xp[f].to_numpy())
                    a = roc_auc_score(yt, m.predict_proba(Xp)[:, 1])
                    rows.append((sym, side, k, "perm", f, base - a))
                for g, cols in GROUPS.items():
                    keep = [c for c in FEATURES if c not in cols]
                    m2 = mk().fit(X.iloc[tr][keep], y[tr])
                    a = roc_auc_score(yt, m2.predict_proba(Xt[keep])[:, 1])
                    rows.append((sym, side, k, "drop", g, base - a))
            print(sym, side, "kesz", flush=True)
    r = pd.DataFrame(rows, columns=["sym", "side", "fold", "kind", "name", "auc_loss"])
    r.to_csv("research/importance.csv", index=False)
    pd.set_option("display.width", 200)
    for kind in ("perm", "drop"):
        t = r[r.kind == kind].groupby(["name", "sym"]).auc_loss.mean().unstack().round(4)
        print(kind)
        print(t.sort_values(t.columns[0], ascending=False))


if __name__ == "__main__":
    run()
