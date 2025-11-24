import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def rmse(true, pred):
    return mean_squared_error(true, pred, squared=False)
def mae(true, pred):
    return mean_absolute_error(true, pred)
