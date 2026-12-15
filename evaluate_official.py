import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

base = 'CMaps'
columns = ['engine_id', 'cycle', 'setting1', 'setting2', 'setting3'] + \
          [f'sensor{i}' for i in range(1, 22)]

# تحميل البيانات
train = pd.read_csv(base + r'\train_FD001.txt', sep=r'\s+', header=None, names=columns)
test = pd.read_csv(base + r'\test_FD001.txt', sep=r'\s+', header=None, names=columns)
true_rul = pd.read_csv(base + r'\RUL_FD001.txt', header=None, names=['RUL'])

# حساب RUL للتدريب (نفس طريقتك)
max_cycle = train.groupby('engine_id')['cycle'].transform('max')
train['RUL'] = (max_cycle - train['cycle']).clip(upper=125)

drop_cols = ['setting3', 'sensor1', 'sensor5', 'sensor6', 'sensor10',
             'sensor16', 'sensor18', 'sensor19']
features = [c for c in train.columns if c not in drop_cols + ['engine_id', 'cycle', 'RUL']]

scaler = StandardScaler()
X_train = scaler.fit_transform(train[features])
y_train = train['RUL']

# آخر دورة لكل محرك في ملف الاختبار
last = test.groupby('engine_id').tail(1)
X_test = scaler.transform(last[features])
y_true = true_rul['RUL'].values

def nasa_score(y_true, y_pred):
    d = y_pred - y_true
    return np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1))

models = {
    'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    'XGBoost': XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42),
}

rows = []
for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    rows.append({
        'Model': name,
        'MAE': np.mean(np.abs(pred - y_true)),
        'RMSE': np.sqrt(np.mean((pred - y_true) ** 2)),
        'NASA_Score': nasa_score(y_true, pred),
    })

print(pd.DataFrame(rows).round(2))