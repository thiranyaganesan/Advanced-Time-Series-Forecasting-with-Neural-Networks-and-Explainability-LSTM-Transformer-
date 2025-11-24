import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple

def generate_synthetic_data(n=3000, seed=0):
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    data = 0.6*np.sin(0.02*t) + 0.25*np.sin(0.05*t) + 0.12*rng.randn(n)
    return pd.DataFrame({'value': data})

def scale_series(series: pd.Series) -> Tuple[pd.Series, MinMaxScaler]:
    s = MinMaxScaler()
    scaled = s.fit_transform(series.values.reshape(-1,1)).flatten()
    return pd.Series(scaled, index=series.index), s

def window_series(values, seq_len):
    X, y = [], []
    for i in range(len(values)-seq_len):
        X.append(values[i:i+seq_len])
        y.append(values[i+seq_len])
    return np.array(X), np.array(y)

def train_val_test_split(values, seq_len, val_size=0.1, test_size=0.1):
    # values: 1D numpy array
    n = len(values)
    test_n = int(n * test_size)
    val_n = int(n * val_size)
    train_end = n - val_n - test_n
    train_vals = values[:train_end]
    val_vals = values[train_end - seq_len: train_end + val_n]  # include context for windowing
    test_vals = values[train_end + val_n - seq_len: ]

    X_train, y_train = window_series(train_vals, seq_len)
    X_val, y_val = window_series(val_vals, seq_len)
    X_test, y_test = window_series(test_vals, seq_len)
    return X_train, y_train, X_val, y_val, X_test, y_test
