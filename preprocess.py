import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def generate_synthetic_data(n=2000, seed=0):
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    data = 0.6*np.sin(0.02*t) + 0.25*np.sin(0.05*t) + 0.1*rng.randn(n)
    return pd.DataFrame({'value': data})

def scale_data(df):
    s = MinMaxScaler()
    df = df.copy()
    df['scaled'] = s.fit_transform(df[['value']])
    return df, s
