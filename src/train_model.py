import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Data 
df = pd.read_csv("data/weather_clean.csv", parse_dates=['date'])

# Fitur mesin yh
df['month'] = df['date'].dt.month
month_dummies = pd.get_dummies(df['month'], prefix='month')
df = pd.concat([df, month_dummies], axis=1)
df.sort_values('date', inplace=True)
df['rainfall_lag1'] = df['rainfall'].shift(1)
df['rainfall_lag2'] = df['rainfall'].shift(2)
df['rainfall_roll3'] = df['rainfall'].rolling(3).mean().shift(1)
df.dropna(inplace=True)

# Fitur yg memungkinan
possible_features = ['temperature', 'humidity', 'PS', 'WS2M', 'ALLSKY_SFC_SW_DWN']
available_features = [col for col in possible_features if col in df.columns]
feature_cols = available_features + \
               [col for col in df.columns if col.startswith('month_')] + \
               ['rainfall_lag1', 'rainfall_lag2', 'rainfall_roll3']

X = df[feature_cols]
y = df['rainfall']

#  Split data (time series)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

#  Scaling fitur numerik (opsional)
num_cols = [col for col in available_features if col in X_train.columns]
if num_cols:
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

# Grid search 
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}
rf = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=TimeSeriesSplit(n_splits=3), scoring='r2')
grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)
best_model = grid_search.best_estimator_

# Model (aduh capek)
y_pred = best_model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R²: {r2:.4f}")
print(f"MAE: {mae:.4f} mm")
print(f"RMSE: {rmse:.4f} mm")

# Fitur pwentinggg! Hidup Jokowi!!
importances = best_model.feature_importances_
print("\nFeature Importances:")
for name, imp in zip(feature_cols, importances):
    print(f"{name}: {imp:.4f}")

os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/rainfall_model.pkl")
with open("models/feature_columns.txt", "w") as f:
    f.write(",".join(feature_cols))

print("udh kesimpen yg mulia diana cantik, saatnya bilang HIDUP JOKOWI!!")