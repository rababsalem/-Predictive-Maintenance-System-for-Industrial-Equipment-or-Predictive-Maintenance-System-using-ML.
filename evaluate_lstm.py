import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

base = 'CMaps/'
W = 50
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


def pad_front(vals, W):
    if len(vals) < W:
        pad = np.repeat(vals[:1], W - len(vals), axis=0)
        vals = np.vstack([pad, vals])
    return vals


def make_train_windows(df, scaler):
    X, y = [], []
    for _, g in df.groupby('engine_id'):
        g = g.sort_values('cycle')
        vals = scaler.transform(g[features].values)
        rul = g['RUL'].values
        padded = np.vstack([np.repeat(vals[:1], W - 1, axis=0), vals])
        for i in range(len(g)):
            X.append(padded[i:i + W])
            y.append(rul[i])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def make_test_windows(df, scaler):
    X = []
    for _, g in df.groupby('engine_id'):
        g = g.sort_values('cycle')
        vals = scaler.transform(g[features].values)
        X.append(pad_front(vals, W)[-W:])
    return np.array(X, dtype=np.float32)


def nasa_score(y_true, y_pred):
    d = y_pred - y_true
    return np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1))


class Net(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1])).squeeze(1)


def run(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    engines = train['engine_id'].unique()
    rng = np.random.RandomState(seed)
    rng.shuffle(engines)
    val_ids = engines[:20]
    tr_df = train[~train['engine_id'].isin(val_ids)]
    va_df = train[train['engine_id'].isin(val_ids)]

    scaler = StandardScaler().fit(tr_df[features].values)
    Xtr, ytr = make_train_windows(tr_df, scaler)
    Xva, yva = make_train_windows(va_df, scaler)
    Xte = make_test_windows(test, scaler)

    Xtr, ytr = torch.tensor(Xtr), torch.tensor(ytr)
    Xva, yva = torch.tensor(Xva), torch.tensor(yva)
    Xte = torch.tensor(Xte)

    model = Net(len(features))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    best, best_state, wait = 1e9, None, 0
    for epoch in range(50):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xva), yva).item()
        if v < best:
            best, wait = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 8:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xte).numpy()
    y_true = true_rul['RUL'].values
    return {
        'Seed': str(seed),
        'MAE': float(np.mean(np.abs(pred - y_true))),
        'RMSE': float(np.sqrt(np.mean((pred - y_true) ** 2))),
        'NASA_Score': float(nasa_score(y_true, pred)),
    }


rows = []
for s in [42, 1, 2]:
    print(f'تدريب LSTM seed={s} ...')
    rows.append(run(s))

res = pd.DataFrame(rows)
mean_row = {
    'Seed': 'mean',
    'MAE': res['MAE'].mean(),
    'RMSE': res['RMSE'].mean(),
    'NASA_Score': res['NASA_Score'].mean(),
}
res = pd.concat([res, pd.DataFrame([mean_row])], ignore_index=True)
res[['MAE', 'RMSE', 'NASA_Score']] = res[['MAE', 'RMSE', 'NASA_Score']].round(2)

print()
print(res)
res.to_csv('results_lstm.csv', index=False)
print('\nانحفظت النتائج بملف results_lstm.csv')