import joblib
rf = joblib.load('rf_model.joblib')
print('RF features:', rf.feature_names_in_)
print('RF n_features:', rf.n_features_in_)

import xgboost as xgb
xgb_model = joblib.load('xgb_model.joblib')
print('XGB features:', xgb_model.feature_names_in_)
print('XGB n_features:', xgb_model.n_features_in_)

from catboost import CatBoostRegressor
cat = CatBoostRegressor()
cat.load_model('cat_boost_model.cbm')
print('CAT features:', cat.feature_names_)
print('CAT n_features:', cat.n_features_in_)