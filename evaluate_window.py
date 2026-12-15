import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

base = 'CMaps/'
columns = ['engine_id', 'cycle', 'setting1', 'setting2', 'setting3'] + \
          [f'sensor{i}' for i in range(1, 22)]

train = pd.read_csv(base + 'train_FD001.txt', sep=r'\s+', header=None, names=columns)
test = pd.read_csv(base + 'test_FD001.txt', sep=r'\s+', header=None, names=columns)
true_rul = pd.read_csv(base + 'RUL_FD001.txt', header=None, names=['RUL'])

max_cycle = train.groupby('engine_id')['cycle'].transform('max')
train['RUL'] = (max_cycle - train['cycle']).clip(upper=125)

drop_cols = ['setting3', 'sensor1', 'sensor5', 'sensor6', 'sensor10',
             'sensor16', 'sensor18', 'sensor19']
features = [c for c in train.columns if c not in drop_cols + ['engine_id', 'cycle', 'RUL']]


def window_stats(w):
    """يلخص نافذة (دورات x حساسات) بـ 7 أرقام لكل حساس"""
    n = len(w)
    t = np.arange(n) - (n - 1) / 2
    denom = (t ** 2).sum()
    if denom > 0:
        slope = (t[:, None] * (w - w.mean(axis=0))).sum(axis=0) / denom
    else:
        slope = np.zeros(w.shape[1])
    return np.concatenate([
        w.mean(axis=0), w.std(axis=0), w[-1], w[-1] - w[0],
        slope, w.min(axis=0), w.max(axis=0)
    ])


def build_train(df, W):
    X, y = [], []
    for _, g in df.groupby('engine_id'):
        g = g.sort_values('cycle')
        vals = g[features].values
        rul = g['RUL'].values
        for i in range(len(g)):
            w = vals[max(0, i - W + 1): i + 1]
            X.append(window_stats(w))
            y.append(rul[i])
    return np.array(X), np.array(y)


def build_test(df, W):
    X = []
    for _, g in df.groupby('engine_id'):
        g = g.sort_values('cycle')
        vals = g[features].values
        w = vals[-W:]
        X.append(window_stats(w))
    return np.array(X)


def nasa_score(y_true, y_pred):
    d = y_pred - y_true
    return np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1))


y_true = true_rul['RUL'].values
rows = []

for W in [30, 50]:
    print(f'تجهيز النافذة W={W} ...')
    X_train, y_train = build_train(train, W)
    X_test = build_test(test, W)

    models = {
        'RandomForest': RandomForestRegressor(n_estimators=200, max_depth=15,
                                              random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8, random_state=42),
    }
    for name, m in models.items():
        print(f'  تدريب {name} ...')
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        rows.append({
            'Window': W,
            'Model': name,
            'MAE': np.mean(np.abs(pred - y_true)),
            'RMSE': np.sqrt(np.mean((pred - y_true) ** 2)),
            'NASA_Score': nasa_score(y_true, pred),
        })

results = pd.DataFrame(rows).round(2)
print()
print(results)
results.to_csv('results_window.csv', index=False)
print('\nانحفظت النتائج بملف results_window.csv')