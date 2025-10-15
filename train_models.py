import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score

# Подгрузка данных
df = pd.read_csv('./data/autos_clean.csv')

# Разделение данных на train и test
error_root_mean_square, error_r2 = [], []
X, y = df.drop(['price'], axis=1), df.price

X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.3,
                                                    random_state=42)

# Вычисляем метрики для моделек регресии
def calculate_the_metrics(title, y_true, y_preds):
    mse_reg = mean_squared_error(y_true, y_preds)
    rmse_reg = np.sqrt(mse_reg)
    r2_reg = r2_score(y_true, y_preds)
    
    error_root_mean_square.append(round(rmse_reg,3))
    error_r2.append(round(r2_reg,3))
    
    print(f"{title} - RMSE: {rmse_reg:.3f} | R^2: {r2_reg:.3f}\n")

# Показываем признаки по важности или значимости
def show_feature_importances(title, model):
    importances_rf = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    
    plt.figure(figsize=(6, 4))
    sns.barplot(x=importances_rf, y=importances_rf.index)
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()



# Model 1 - Random Forest
rf_regressor = RandomForestRegressor(
    max_depth=7,
    random_state=42,
)
rf_regressor.fit(X_train, y_train)

# Predict on train and test sets
y_pred_train_rf = rf_regressor.predict(X_train)
y_pred_test_rf = rf_regressor.predict(X_test)

#calculate_the_metrics("Random Forest Regressor (Train)", y_train, y_pred_train_rf)
calculate_the_metrics("Random Forest Regressor (Test)", y_test, y_pred_test_rf)

#show_feature_importances("Feature Importances (Random Forest)", rf_regressor)


# Model 2 - Light GBM
lgbm_regressor = lgb.LGBMRegressor(objective='regression',
                                   random_state=42)
lgbm_regressor.fit(X_train, y_train)

# Make predictions
y_pred_train_lgbm = lgbm_regressor.predict(X_train)
y_pred_test_lgbm = lgbm_regressor.predict(X_test)

#calculate_the_metrics("LightGBM Regressor (Train)", y_train, y_pred_train_lgbm)
calculate_the_metrics("LightGBM Regressor (Test)", y_test, y_pred_test_lgbm)

#show_feature_importances("Feature Importances (LightGBM)", lgbm_regressor)


# Model 3 - Gradient Boosting
gb_regressor = GradientBoostingRegressor(random_state=42)
gb_regressor.fit(X_train, y_train)

# Make predictions
y_pred_train_gb = gb_regressor.predict(X_train)
y_pred_test_gb = gb_regressor.predict(X_test)

#calculate_the_metrics("Gradient Boosting Regressor (Train)", y_train, y_pred_train_gb)
calculate_the_metrics("Gradient Boosting Regressor (Test)", y_test, y_pred_test_gb)

#show_feature_importances("Feature Importances (Gradient Boosting)", gb_regressor)


# Model 4 - XGBoost
xgb_regressor = XGBRegressor(tree_method='hist')
xgb_regressor.fit(X_train, y_train)

# Make predictions
y_pred_train_xgb = xgb_regressor.predict(X_train)
y_pred_test_xgb = xgb_regressor.predict(X_test)

#calculate_the_metrics("XGBoost Regressor (Train)", y_train, y_pred_train_xgb)
calculate_the_metrics("XGBoost Regressor (Test)", y_test, y_pred_test_xgb)

#show_feature_importances("Feature Importances (XGBoost)", xgb_regressor)


# Model 5 - CatBoost
cb_regressor = CatBoostRegressor(random_seed=42,
                                 verbose=0)
cb_regressor.fit(X_train, y_train)

# Make predictions
y_pred_train_cb = cb_regressor.predict(X_train)
y_pred_test_cb = cb_regressor.predict(X_test)

#calculate_the_metrics("CatBoost Regressor (Train)", y_train, y_pred_train_cb)
calculate_the_metrics("CatBoost Regressor (Test)", y_test, y_pred_test_cb)

#show_feature_importances("Feature Importances (CatBoost)", xgb_regressor)


# Resulsts
data = {
    'Models': [
        'Random Forest', 
        'LightGBM', 
        'Gradient Boosting', 
        'XGBoost',
        'CatBoost'
    ], 
    'RMSE': error_root_mean_square, 
    'R^2': error_r2
}
model_data = pd.DataFrame(data).sort_values(by='R^2')

print("Сравнение моделек по метрикам:\n", model_data)