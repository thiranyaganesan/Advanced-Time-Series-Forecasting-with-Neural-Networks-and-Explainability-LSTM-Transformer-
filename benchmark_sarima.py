import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error

def sarima_forecast(series, order=(1,0,1), seasonal_order=(0,0,0,0), steps=100):
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    pred = res.get_forecast(steps=steps).predicted_mean
    return pred

if __name__ == '__main__':
    s = pd.Series(np.sin(np.arange(200)*0.05) + 0.1*np.random.randn(200))
    pred = sarima_forecast(s, order=(2,0,2), seasonal_order=(1,0,1,24), steps=20)
    print(pred[:5])
