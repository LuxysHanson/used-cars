import os
import json
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from joblib import dump

# Подгрузка данных
df = pd.read_csv('data/autos_train.csv')

with open("models/metadata.json", "r") as f:
    META = json.load(f)

# Разделение данных на train и test
X, y = df.drop(['price'], axis=1), df['price']

# Impute/scale/encode
numeric_columns = X.select_dtypes(include=['number']).columns.tolist()
num_transformer = Pipeline(steps=[
    #("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
cat_transformer = Pipeline(steps=[
    #("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, numeric_columns),
        ("cat", cat_transformer, categorical_columns)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.3,
                                                    random_state=42)


# CatBoost
cb_regressor = CatBoostRegressor(random_seed=42, 
                              verbose=0)
cb_regressor.fit(X_train, y_train, cat_features=categorical_columns)

# Full pipeline
pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", cb_regressor)
])

# Parameter grid
param_grid = {
    "regressor__iterations": [100, 500, 1000],
    "regressor__depth": [6, 8, 10],
    "regressor__learning_rate": [0.05, 0.1, 0.09],
}

# 5-fold CV
cv = KFold(n_splits=3, shuffle=True, random_state=42)

scoring = {
    'neg_root_mean_squared_error': 'neg_root_mean_squared_error', 
    'r2': 'r2'
}

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring=scoring,
    refit='neg_root_mean_squared_error',
    cv=cv,
    n_jobs=-1,
    verbose=1,
    error_score='raise'
)

# Fit
try:
    grid.fit(X_train, y_train)
except KeyError as e:
    print(f"Error: Column not found - {e}")


# Best model & performance
best_model = grid.best_estimator_
print("Best CV scores:", grid.best_score_)
print("Best params:", grid.best_params_)

# Test metrics
y_preds = best_model.predict(X_test)
mse_regressor = mean_squared_error(y_test, y_preds)
r2_regressor = r2_score(y_test, y_preds)
    
print(f"CatBoost Regressor (Test) - RMSE: {np.sqrt(mse_regressor):.3f} | R^2: {r2_regressor:.3f}\n")

# Save artifacts
os.makedirs("models", exist_ok=True)

# Save best estimator (pipeline with preprocessor + tuned XGB)
dump(best_model, "models/used_cars_catboost_best.joblib")

# Save metadata (bounds/categories)
with open("models/metadata.json", "w") as f:
    json.dump(
        META | {
            "cv": {"n_splits": 3, "scoring": "neg_root_mean_squared_error"},
            "best_params": grid.best_params_,
            "best_cv_score": grid.best_score_,
            "test_rmse": np.sqrt(mse_regressor)
        },
        f,
        indent=2
    )

print(f"Meta данные сохранились в файле - models/metadata.json.\n")

# Save test set as CSV (features + target)
test_df = X_test.copy()
test_df["price"] = y_test.values
test_df.to_csv("models/test_set.csv", index=False)

print("Saved best model to models/used_cars_catboost_best.joblib")
print("Saved test set to models/test_set.csv")