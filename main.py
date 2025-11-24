import torch
import numpy as np
from preprocess import generate_synthetic_data, scale_data
from model import LSTMModel

if __name__ == '__main__':
    df = generate_synthetic_data()
    df, scaler = scale_data(df)
    seq_len = 24
    X, y = [], []
    vals = df['scaled'].values
    for i in range(len(vals)-seq_len):
        X.append(vals[i:i+seq_len])
        y.append(vals[i+seq_len])
    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(-1)

    model = LSTMModel()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.MSELoss()

    for epoch in range(5):
        opt.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        print('epoch', epoch, 'loss', float(loss))
