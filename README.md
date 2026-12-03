# Analysis code

Python scripts used for the model comparison, SHAP analysis and prediction-interval estimation in the accompanying manuscript.

## Requirements

Install with `pip install -r requirements.txt`. The results reported in the manuscript were obtained with Python 3.13.5, xgboost 3.4.1 and shap 0.54.1; output may differ slightly with other library versions.

## Input data

The soil sample data are not included because of institutional restrictions. To run the scripts, place these two CSV files in the same folder as the scripts:

- `建模数据处理完成.csv`: modelling samples. Column 1 is an ID; columns 2-3 are X/Y coordinates; column 4 is SOC (g/kg); columns 5 onward are environmental factors.
- `预测数据处理完成.csv`: 100 m prediction grid used by `uncertainty_analysis.py`; must contain X, Y and the same environmental factor columns (matched by name).

Column names are sanitized internally. The categorical soil-type and land-use factors are represented by dummy columns in the input CSV.

## Scripts

- `cv_repeated_kfold.py`: repeated random 10-fold CV (5 repeats) for XGBoost and GXGBoost on identical splits. Outputs per-fold metrics and their mean, SD and 95% CI.
- `cv_spatial_block.py`: 10-fold spatial block CV using 10 km blocks.
- `shap_analysis.py`: global SHAP ranking of the 14 factors (`shap_14_factors.csv`; the dummy columns of soil type and land use are summed into ST and LUT), coordinate/quadratic-trend comparison, grouped SHAP, correlation matrix and VIF.
- `uncertainty_analysis.py`: 90% prediction intervals from quantile regression (0.05 and 0.95 quantiles), out-of-fold coverage under both partitions, and the 100 m interval-width grid.

All outputs are written to a `results` subfolder created automatically.

## Model settings

XGBoost hyperparameters are identical in all scripts: `n_estimators=39`, `eta=0.05`, `max_depth=4`, `min_child_weight=1`, `subsample=0.7`, `colsample_bytree=0.7`, `gamma=0`, `reg_lambda=1`, `reg_alpha=1`, `seed=19`. The quantile models in `uncertainty_analysis.py` use the same settings with `objective=reg:quantileerror`. GXGBoost uses an adaptive kernel with bandwidth 710, spatial weights enabled, varying fusion weights and `alpha_wt=0.5`. Both cross-validation scripts use seed 19 so that the two models and the two partitions are identical.
