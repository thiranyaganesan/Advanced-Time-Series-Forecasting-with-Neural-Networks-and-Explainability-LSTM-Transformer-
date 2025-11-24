import optuna
import numpy as np
import torch
from models.lstm import LSTMModel
from training import train_model
from preprocess import generate_synthetic_data, scale_series, train_val_test_split

def objective(trial):
    data = generate_synthetic_data(n=1500)
    series, scaler = scale_series(data['value'])
    seq_len = trial.suggest_int('seq_len', 12, 48)
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(series.values, seq_len, val_size=0.1, test_size=0.1)
    # reshape for model: (batch, seq_len, input_dim)
    X_train = X_train.reshape(-1, seq_len, 1)
    X_val = X_val.reshape(-1, seq_len, 1)
    X_test = X_test.reshape(-1, seq_len, 1)
    hidden = trial.suggest_categorical('hidden_dim', [32, 64, 128])
    num_layers = trial.suggest_int('num_layers', 1, 3)
    lr = trial.suggest_loguniform('lr', 1e-4, 1e-2)
    model = LSTMModel(input_dim=1, hidden_dim=hidden, num_layers=num_layers)
    model, history = train_model(model, X_train, y_train, X_val, y_val, epochs=8, batch_size=128, lr=lr)
    # use last val_loss as objective
    return history['val_loss'][-1]

if __name__ == '__main__':
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=10)
    print('Best params:', study.best_params)
