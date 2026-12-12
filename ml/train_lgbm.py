import glob
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from config import CFG
from ml.features import FEATURES, add_basis, add_features
from ml.labeling import add_labels


def load(venue, sym):
    files = sorted(glob.glob(f"{CFG.data_dir}/{venue}_{sym}_*.parquet"))
    if not files:
        return None
    return pd.concat([pd.read_parquet(f) for f in files]).sort_values("ts").reset_index(drop=True)


def build(sym):
    li, bi = load("lighter", sym), load("binance", sym)
    if li is None or bi is None:
        return None
    df = add_basis(add_features(li, CFG.levels), bi)
    df = add_labels(df).dropna(subset=FEATURES)
    return df.reset_index(drop=True)


def make_model():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, verbose=-1)


def _t(ms):
    return pd.to_datetime(ms, unit="ms").strftime("%m-%d %H:%M")


def train():
    gap = int(CFG.horizon_s * 1000 / CFG.snapshot_ms)
    os.makedirs(os.path.dirname(CFG.model_path), exist_ok=True)
    for sym in CFG.symbols:
        df = build(sym)
        if df is None or len(df) < 20 * gap:
            print(sym, "kevés adat, kihagyva")
            continue
        X = df[FEATURES]
        print(f"{sym}: {len(df)} sor, {_t(df.ts.iloc[0])} - {_t(df.ts.iloc[-1])} UTC")
        for side in ("bid", "ask"):
            y = df[f"y_{side}"]
            print(f"{sym} {side}: pozitív arány {y.mean():.3f}")
            aucs = []
            for i, (tr, te) in enumerate(TimeSeriesSplit(5, gap=gap).split(X)):
                yte = y.iloc[te]
                if yte.nunique() < 2:
                    auc = float("nan")
                else:
                    m = make_model().fit(X.iloc[tr], y.iloc[tr])
                    auc = roc_auc_score(yte, m.predict_proba(X.iloc[te])[:, 1])
                aucs.append(auc)
                print(f"  fold {i}: train {len(tr)}, test {len(te)} "
                      f"({_t(df.ts.iloc[te[0]])} - {_t(df.ts.iloc[te[-1]])}), "
                      f"pozitív {yte.mean():.3f}, AUC {auc:.3f}")
            print(sym, side, "walk-forward AUC:", [round(a, 3) for a in aucs])
            valid = [a for a in aucs if not np.isnan(a)]
            if valid:
                print(f"  átlag {np.mean(valid):.3f} ± {np.std(valid):.3f} ({len(valid)} érvényes fold)")
            final = make_model().fit(X, y)
            final.booster_.save_model(CFG.model_path.format(sym=sym, side=side))
            imp = pd.Series(final.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
            print("  top feature (gain):", ", ".join(f"{k} {v / imp.sum():.0%}" for k, v in imp.head(5).items()))
