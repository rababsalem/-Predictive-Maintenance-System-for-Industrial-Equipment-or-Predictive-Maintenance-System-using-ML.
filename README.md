 # Predictive Maintenance: RUL Prediction on NASA C-MAPSS (FD001)

Remaining Useful Life (RUL) prediction for turbofan engines using the NASA C-MAPSS FD001 dataset. The project compares Random Forest, XGBoost, and LSTM models under a unified preprocessing pipeline, studies how the input window length affects accuracy, and includes an interactive Streamlit dashboard.

> Status: a research manuscript based on this work is in preparation.

---

## Key Finding

Giving the models a window of recent cycles instead of a single cycle clearly reduced the error. On the official FD001 test set (last cycle of each of the 100 test engines), RMSE dropped from about 18 to about 14.4 for tree-based models.

| Model | Input | MAE | RMSE | NASA Score |
|---|---|---|---|---|
| Random Forest | 1 cycle | 13.13 | 18.12 | 914.50 |
| XGBoost | 1 cycle | 13.00 | 17.81 | 829.27 |
| Random Forest | 30 cycles | 12.96 | 17.87 | 764.42 |
| XGBoost | 30 cycles | 11.44 | 15.43 | 387.38 |
| Random Forest | 50 cycles | 10.62 | 14.31 | 361.39 |
| XGBoost | 50 cycles | 10.51 | 14.49 | 329.24 |
| LSTM (mean of 3 seeds) | 50 cycles | 11.66 | 15.79 | 468.20 |

Lower is better for all metrics. The LSTM RMSE ranged from 14.14 to 16.86 across seeds.

---

## Method

- **Data:** NASA C-MAPSS FD001 (100 training engines, 100 test engines, 21 sensors, 1 operating condition).
- **Target:** RUL per cycle, clipped at 125 cycles (piecewise linear target).
- **Preprocessing:** 8 constant columns removed (`setting3`, `sensor1`, `sensor5`, `sensor6`, `sensor10`, `sensor16`, `sensor18`, `sensor19`); z-score scaling for the LSTM.
- **Window features (tree models):** mean, standard deviation, last value, delta (last minus first), slope, min, and max of each sensor over the last W cycles.
- **Models:** Random Forest, XGBoost, and a single-layer LSTM (64 units, PyTorch).
- **Evaluation:** last window of each test engine against the official `RUL_FD001.txt`; metrics are MAE, RMSE, and the NASA asymmetric scoring function.

---

## Dashboard

An interactive Streamlit app shows actual vs. predicted RUL per engine, summary KPIs, and the largest prediction errors, backed by a SQLite database.

Note: the dashboard uses the first baseline (Random Forest on single-cycle inputs, evaluated on 20 held-out training engines over all cycles: MAE 12.37, RMSE 17.10). These numbers are **not** comparable to the official test-set results in the table above.

---

## Limitations

- FD001 only (single operating condition, single fault mode).
- The LSTM was not hyperparameter-tuned.
- Tree models were trained on all 100 training engines, while the LSTM used 80 (20 for validation and early stopping).
- The window length was compared on the official test set, so the choice of W is not independent of the test data.
- The difference between Random Forest and XGBoost at W=50 is small and may not be meaningful (single test set of 100 engines).
- Results use a different preprocessing pipeline from published papers, so comparisons with the literature are approximate.

---

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, PyTorch, SQLite/SQLAlchemy, Streamlit, Plotly.

---

## Repository Structure

```text
├── Preprocessin.py          # Data loading, RUL calculation and cleaning
├── train_model.py           # Random Forest baseline
├── database.py              # SQLite database creation and queries
├── dashboard.py             # Streamlit dashboard
├── evaluate_official.py     # Official test-set evaluation (single-cycle inputs)
├── evaluate_window.py       # Window-feature experiments (W = 30, 50)
├── evaluate_lstm.py         # LSTM experiments (3 seeds)
├── results_window.csv       # Results for the window experiments
├── results_lstm.csv         # Results for the LSTM experiments
├── requirements.txt
└── README.md
```

---

## Getting the Data

The dataset is not included in this repository. Download the NASA C-MAPSS dataset (NASA Prognostics Data Repository, also mirrored on Kaggle), extract it, and place the files in a folder named `CMaps/`:

```text
CMaps/
├── train_FD001.txt
├── test_FD001.txt
└── RUL_FD001.txt
```

---

## How to Run

```bash
pip install -r requirements.txt

python evaluate_official.py    # RF and XGBoost, single-cycle inputs
python evaluate_window.py      # RF and XGBoost, window features (W = 30, 50)
python evaluate_lstm.py        # LSTM, 3 seeds
streamlit run dashboard.py     # interactive dashboard
```

---

## Reference

A. Saxena and K. Goebel, "Turbofan Engine Degradation Simulation Data Set," NASA Ames Prognostics Data Repository, 2008.
