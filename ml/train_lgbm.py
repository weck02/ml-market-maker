import glob
import os

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from config import CFG
from ml.features import FEATURES, add_basis, add_features
from ml.labeling import add_labels


def load(venue):
    files = sorted(glob.glob(f"{CFG.data_dir}/{venue}_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files]).sort_values("ts").reset_index(drop=True)


def build():
    df = add_basis(add_features(load("lighter"), CFG.levels), load("binance"))
    df = add_labels(df).dropna(subset=FEATURES)
    return df.reset_index(drop=True)


def make_model():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, verbose=-1)


def train():
    df = build()
    gap = int(CFG.horizon_s * 1000 / CFG.snapshot_ms)
    os.makedirs(os.path.dirname(CFG.model_path), exist_ok=True)
    X = df[FEATURES]
    for side in ("bid", "ask"):
        y = df[f"y_{side}"]
        aucs = []
        for tr, te in TimeSeriesSplit(5, gap=gap).split(X):
            m = make_model().fit(X.iloc[tr], y.iloc[tr])
            aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
        print(side, "walk-forward AUC:", [round(a, 3) for a in aucs])
        make_model().fit(X, y).booster_.save_model(CFG.model_path.format(side=side))
