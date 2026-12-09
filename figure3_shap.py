# -*- coding: utf-8 -*-
"""Figure 3: global SHAP ranking of the 14 environmental factors.

The ranking is computed from the global component of the GXGBoost model
fitted on the 899 training samples of the 75/25 split (random_state = 91).
Soil-type and land-use dummy columns are summed within each sample into
ST and LUT before taking the absolute SHAP value, giving 14 factors.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import shap

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "建模数据处理完成.csv")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

PARAMS = {"objective": "reg:squarederror", "n_estimators": 39, "eta": 0.05,
          "max_depth": 4, "min_child_weight": 1, "subsample": 0.7,
          "colsample_bytree": 0.7, "gamma": 0, "reg_lambda": 1,
          "reg_alpha": 1, "seed": 19}

df = pd.read_csv(DATA_PATH)
X = df.iloc[:, 4:].astype(np.float32)
X.columns = X.columns.str.replace(r"[^a-zA-Z0-9_\u4e00-\u9fff]", "_", regex=True)
y = df.iloc[:, 3].astype(np.float64)
xy = df.iloc[:, 1:3].astype(np.float64)
xy.columns = ["X", "Y"]

# 75/25 split. The 899 training samples are used for Figure 3.
x_train, x_test, y_train, y_test, xy_train, xy_test = train_test_split(
    X, y, xy, train_size=0.75, random_state=91)
x_train = x_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)

model = XGBRegressor(**PARAMS).fit(x_train, y_train)
sv = np.asarray(shap.TreeExplainer(model).shap_values(x_train))
if sv.ndim == 3:
    sv = sv[:, :, 0]

# Aggregate one-hot columns of soil type and land use per sample.
fac = {}
for k, c in enumerate(x_train.columns):
    name = "ST" if c.startswith("土壤类_") else "LUT" if c.startswith("土地利_") else c
    fac[name] = fac.get(name, 0) + sv[:, k]
f14 = pd.Series({k: np.abs(v).mean() for k, v in fac.items()}).sort_values(ascending=False)
out = pd.DataFrame({"factor": f14.index, "meanAbsSHAP": f14.values})
out.to_csv(os.path.join(OUT_DIR, "shap_14_factors.csv"),
           index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
print("Saved shap_14_factors.csv from 899 training samples to", OUT_DIR)
