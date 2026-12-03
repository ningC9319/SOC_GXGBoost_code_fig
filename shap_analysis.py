# -*- coding: utf-8 -*-
"""Global SHAP, coordinate/trend-surface test and grouped SHAP."""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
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
xy = df.iloc[:, 1:3].astype(np.float64)
xy.columns = ["X", "Y"]
X = df.iloc[:, 4:].astype(np.float32)
X.columns = X.columns.str.replace(r"[^a-zA-Z0-9_\u4e00-\u9fff]", "_", regex=True)
y = df.iloc[:, 3].astype(np.float64)

def mean_abs_shap(model, Xdf):
    sv = np.asarray(shap.TreeExplainer(model).shap_values(Xdf))
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    return pd.Series(np.abs(sv).mean(axis=0), index=Xdf.columns)

# Baseline and coordinate/trend-surface model.
shap_a = mean_abs_shap(XGBRegressor(**PARAMS).fit(X, y), X)
Xb = X.copy()
Xb["coord_X"] = xy["X"].astype(np.float32)
Xb["coord_Y"] = xy["Y"].astype(np.float32)
Xb["X2"] = (xy["X"] - xy["X"].mean()).astype(np.float32) ** 2
Xb["Y2"] = (xy["Y"] - xy["Y"].mean()).astype(np.float32) ** 2
Xb["XY"] = ((xy["X"] - xy["X"].mean()) * (xy["Y"] - xy["Y"].mean())).astype(np.float32)
shap_b = mean_abs_shap(XGBRegressor(**PARAMS).fit(Xb, y), Xb)

comp = pd.DataFrame({"baseline_meanAbsSHAP": shap_a})
comp["coord_model_meanAbsSHAP"] = shap_b.reindex(comp.index)
comp["change"] = comp["coord_model_meanAbsSHAP"] - comp["baseline_meanAbsSHAP"]
comp["change_pct"] = comp["change"] / comp["baseline_meanAbsSHAP"] * 100
comp["rank_baseline"] = comp["baseline_meanAbsSHAP"].rank(ascending=False).astype(int)
comp["rank_coord"] = comp["coord_model_meanAbsSHAP"].rank(ascending=False).astype(int)
comp.sort_values("baseline_meanAbsSHAP", ascending=False).to_csv(
    os.path.join(OUT_DIR, "shap_coord_comparison.csv"), encoding="utf-8-sig")

# Grouped SHAP contributions.
cols = list(X.columns)
groups = {
    "Climate": [c for c in cols if c in ["温度", "降雨"]],
    "Topography": [c for c in cols if c in ["dem", "坡度", "水系距"]],
    "Vegetation": [c for c in cols if c in ["NDVI", "NPP"]],
    "Soil physicochemical": [c for c in cols if c in ["ph", "容重", "ak", "an", "ap"]],
    "Soil type": [c for c in cols if c.startswith("土壤类_")],
    "Land use": [c for c in cols if c.startswith("土地利_")],
}
total = shap_a.sum()
grp = pd.DataFrame([{"group": g, "n_vars": len(v),
                     "meanAbsSHAP_sum": shap_a[v].sum(),
                     "share_pct": shap_a[v].sum() / total * 100}
                    for g, v in groups.items() if v])
grp.sort_values("meanAbsSHAP_sum", ascending=False).to_csv(
    os.path.join(OUT_DIR, "shap_grouped.csv"), index=False, encoding="utf-8-sig")

# Fourteen-factor ranking (Fig. 3). The dummy columns of soil type and land
# use are summed per sample into ST and LUT before the absolute value is taken.
sv = np.asarray(shap.TreeExplainer(
    XGBRegressor(**PARAMS).fit(X, y)).shap_values(X))
if sv.ndim == 3:
    sv = sv[:, :, 0]
fac = {}
for k, c in enumerate(X.columns):
    name = "ST" if c.startswith("土壤类_") else "LUT" if c.startswith("土地利_") else c
    fac[name] = fac.get(name, 0) + sv[:, k]
f14 = pd.Series({k: np.abs(v).mean() for k, v in fac.items()}).sort_values(ascending=False)
pd.DataFrame({"factor": f14.index, "meanAbsSHAP": f14.values}).to_csv(
    os.path.join(OUT_DIR, "shap_14_factors.csv"), index=False, encoding="utf-8-sig")

# Correlation matrix and VIF of continuous factors.
cont = ["容重", "水系距", "坡度", "温度", "降雨", "ph", "NPP", "NDVI",
        "dem", "ak", "an", "ap"]
cont = [c for c in cont if c in df.columns]
df[cont].corr().to_csv(os.path.join(OUT_DIR, "covariate_correlation.csv"),
                       encoding="utf-8-sig")
vif = []
for c in cont:
    others = [o for o in cont if o != c]
    r2 = LinearRegression().fit(df[others], df[c]).score(df[others], df[c])
    vif.append({"feature": c, "VIF": 1.0 / max(1e-9, 1.0 - r2)})
pd.DataFrame(vif).to_csv(os.path.join(OUT_DIR, "VIF.csv"),
                         index=False, encoding="utf-8-sig")
print("Saved SHAP results to", OUT_DIR)
