import numpy as np
import torch
from preprocess import generate_synthetic_data, scale_series, train_val_test_split
from models.lstm import LSTMModel
from training import train_model
from evaluation import rmse, mae

def run_basic_workflow():
    df = generate_synthetic_data(n=2000)
    series, scaler = scale_series(df['value'])
    seq_len = 24
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(series.values, seq_len, val_size=0.1, test_size=0.1)
    X_train = X_train.reshape(-1, seq_len, 1)
    X_val = X_val.reshape(-1, seq_len, 1)
    X_test = X_test.reshape(-1, seq_len, 1)
    model = LSTMModel(input_dim=1, hidden_dim=64, num_layers=2)
    model, history = train_model(model, X_train, y_train, X_val, y_val, epochs=15, batch_size=128, lr=1e-3)
    # Evaluate on test
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()
    print('Test RMSE:', rmse(y_test, preds))
    print('Test MAE:', mae(y_test, preds))

if __name__ == '__main__':
    run_basic_workflow()
