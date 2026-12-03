# -*- coding: utf-8 -*-
"""90% prediction intervals from quantile regression (0.05 and 0.95 quantiles).

Out-of-fold coverage is computed under the same two partitions as the model
comparison (5 repeats x 10 folds; 10 km spatial blocks x 10 folds). The fitted
models are then applied to the 100 m grid to map the interval width.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "建模数据处理完成.csv")
PRED_PATH = os.path.join(HERE, "预测数据处理完成.csv")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

# Same hyperparameters as the SOC prediction model.
PARAMS = {"objective": "reg:squarederror", "n_estimators": 39, "eta": 0.05,
          "max_depth": 4, "min_child_weight": 1, "subsample": 0.7,
          "colsample_bytree": 0.7, "gamma": 0, "reg_lambda": 1,
          "reg_alpha": 1, "seed": 19}
BLOCK_SIZE = 10000.0    # metres, 10 km blocks
Q_LOW, Q_HIGH = 0.05, 0.95


def qmodel(alpha):
    p = dict(PARAMS)
    p["objective"] = "reg:quantileerror"
    p["quantile_alpha"] = alpha
    return XGBRegressor(**p, n_jobs=1)


df = pd.read_csv(DATA_PATH)
xy = df.iloc[:, 1:3].astype(np.float64)
xy.columns = ["X", "Y"]
X = df.iloc[:, 4:].astype(np.float32)
X.columns = X.columns.str.replace(r"[^a-zA-Z0-9_\u4e00-\u9fff]", "_", regex=True)
y = df.iloc[:, 3].astype(np.float64)


def oof_intervals(splits):
    """Lower and upper bounds predicted for every held-out sample."""
    out = []
    for tr, te in splits:
        lo = qmodel(Q_LOW).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        hi = qmodel(Q_HIGH).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        out.append(pd.DataFrame({"y": y.iloc[te].values,
                                 "lo": np.minimum(lo, hi),
                                 "hi": np.maximum(lo, hi)}))
    return pd.concat(out, ignore_index=True)


# Partition 1: 5 repeats x 10 random folds (same seed as cv_repeated_kfold.py).
rep = oof_intervals(RepeatedKFold(n_splits=10, n_repeats=5, random_state=19).split(X))

# Partition 2: 10 km blocks assigned to 10 folds (same as cv_spatial_block.py).
coords = xy.to_numpy()
bx = np.floor((coords[:, 0] - coords[:, 0].min()) / BLOCK_SIZE).astype(int)
by = np.floor((coords[:, 1] - coords[:, 1].min()) / BLOCK_SIZE).astype(int)
blocks = bx * (by.max() + 1) + by
ub = np.unique(blocks)
np.random.default_rng(19).shuffle(ub)
blk_splits = []
for g in np.array_split(ub, 10):
    m = np.isin(blocks, g)
    blk_splits.append((np.where(~m)[0], np.where(m)[0]))
blk = oof_intervals(blk_splits)

summary = []
for name, oof in [("5-repeat 10-fold OOF", rep), ("spatial block 10-fold OOF", blk)]:
    width = oof["hi"] - oof["lo"]
    covered = (oof["y"] >= oof["lo"]) & (oof["y"] <= oof["hi"])
    summary.append({"scheme": name, "n": len(oof),
                    "coverage_90PI": covered.mean(), "mean_width": width.mean()})
    print("%s: 90%% PI coverage %.2f%%, mean width %.2f g/kg"
          % (name, covered.mean() * 100, width.mean()))
pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, "pi_coverage.csv"),
                             index=False, encoding="utf-8-sig")

# Interval width on the 100 m prediction grid.
q_low = qmodel(Q_LOW).fit(X, y)
q_high = qmodel(Q_HIGH).fit(X, y)
header = pd.read_csv(PRED_PATH, nrows=0)
header.columns = header.columns.str.replace(r"[^a-zA-Z0-9_\u4e00-\u9fff]", "_", regex=True)
cols = ["X", "Y"] + list(X.columns)
out_csv = os.path.join(OUT_DIR, "uncertainty_grid_100m.csv")
first = True
for chunk in pd.read_csv(PRED_PATH, chunksize=200000):
    chunk.columns = header.columns
    g = chunk[cols].copy()
    p_low = q_low.predict(g[list(X.columns)])
    p_high = q_high.predict(g[list(X.columns)])
    l, h = np.minimum(p_low, p_high), np.maximum(p_low, p_high)
    pd.DataFrame({"X": g["X"].values, "Y": g["Y"].values,
                  "q05": l, "q95": h, "PI_width": h - l}).to_csv(
        out_csv, mode="w" if first else "a", header=first,
        index=False, encoding="utf-8-sig")
    first = False
print("Saved interval-width grid to", out_csv)
