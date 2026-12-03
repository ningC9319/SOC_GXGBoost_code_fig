# -*- coding: utf-8 -*-
"""Repeated K-fold CV (5 repeats x 10 folds) for XGBoost and GXGBoost."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import geoxgboost as gx

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "建模数据处理完成.csv")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

PARAMS = {"objective": "reg:squarederror", "n_estimators": 39, "eta": 0.05,
          "max_depth": 4, "min_child_weight": 1, "subsample": 0.7,
          "colsample_bytree": 0.7, "gamma": 0, "reg_lambda": 1,
          "reg_alpha": 1, "seed": 19}
BW, KERNEL, ALPHA_WT = 710, "Adaptive", 0.5
METRICS = ["MAE", "MSE", "RMSE", "R2"]

df = pd.read_csv(DATA_PATH)
xy = df.iloc[:, 1:3].astype(np.float64)
xy.columns = ["X", "Y"]
X = df.iloc[:, 4:].astype(np.float32)
X.columns = X.columns.str.replace(r"[^a-zA-Z0-9_\u4e00-\u9fff]", "_", regex=True)
y = df.iloc[:, 3].astype(np.float64)

splits = list(RepeatedKFold(n_splits=10, n_repeats=5, random_state=19).split(X))
rows = []
for rep in range(5):
    for k in range(10):
        tr, te = splits[rep * 10 + k]
        xt = X.iloc[tr].reset_index(drop=True)
        xv = X.iloc[te].reset_index(drop=True)
        yt = y.iloc[tr].reset_index(drop=True)
        yv = y.iloc[te].reset_index(drop=True)
        xy_tr = xy.iloc[tr].reset_index(drop=True)
        xy_te = xy.iloc[te].reset_index(drop=True)

        xgb = XGBRegressor(**PARAMS).fit(xt, yt)
        pred_x = xgb.predict(xv)

        local = gx.gxgb(xt, yt, xy_tr, PARAMS, bw=BW, Kernel=KERNEL,
                        spatial_weights=True, alpha_wt_type="varying", alpha_wt=ALPHA_WT)
        pred_g = np.asarray(gx.predict_gxgb(xv, xy_te, xy_tr,
                                            local, alpha_wt=ALPHA_WT)).ravel()

        row = {"repeat": rep + 1, "fold": k + 1, "n_test": len(te)}
        for m, fn in [("MAE", mean_absolute_error), ("MSE", mean_squared_error),
                      ("R2", r2_score)]:
            mx, mg = fn(yv, pred_x), fn(yv, pred_g)
            row["XGB_" + m], row["GXGB_" + m], row["diff_" + m] = mx, mg, mg - mx
        row["XGB_RMSE"] = np.sqrt(mean_squared_error(yv, pred_x))
        row["GXGB_RMSE"] = np.sqrt(mean_squared_error(yv, pred_g))
        row["diff_RMSE"] = row["GXGB_RMSE"] - row["XGB_RMSE"]
        rows.append(row)
        print("Rep%d fold%d done" % (rep + 1, k + 1))

fold = pd.DataFrame(rows)
fold.to_csv(os.path.join(OUT_DIR, "repeated_fold_results.csv"),
            index=False, encoding="utf-8-sig")

summary = []
for m in METRICS:
    for typ, col in [("XGB", "XGB_" + m), ("GXGB", "GXGB_" + m),
                     ("diff", "diff_" + m)]:
        v = fold[col].values
        summary.append({"metric": m, "type": typ, "mean": v.mean(),
                        "std": v.std(ddof=1), "ci_low": np.percentile(v, 2.5),
                        "ci_high": np.percentile(v, 97.5)})
pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, "repeated_summary.csv"),
                             index=False, encoding="utf-8-sig")
print("Saved repeated results to", OUT_DIR)
