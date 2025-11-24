import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error

def train_model(model, X_train, y_train, X_val, y_val, epochs=20, batch_size=64, lr=1e-3, device='cpu'):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    history = {'train_loss':[], 'val_loss':[]}
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        model.eval()
        val_preds, val_trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                val_preds.append(pred.cpu().numpy())
                val_trues.append(yb.cpu().numpy())
        val_preds = np.concatenate(val_preds).ravel()
        val_trues = np.concatenate(val_trues).ravel()
        val_rmse = mean_squared_error(val_trues, val_preds, squared=False)
        val_mae = mean_absolute_error(val_trues, val_preds)
        history['train_loss'].append(np.mean(train_losses))
        history['val_loss'].append(val_rmse)
        print(f'Epoch {epoch}: train_loss={history['"' + 'train_loss' + '"' + '][-1]:.6f}, val_rmse={val_rmse:.6f}, val_mae={val_mae:.6f}')
    return model, history
