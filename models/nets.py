"""Neural network used for both ML models.

Model A (pure ML):    input features -> full temperature curve
Model C (residual):   input features -> (FD curve - Rosenthal curve)

Both use the SAME architecture and hyper-parameters, so the comparison is fair:
the only difference is what the network is asked to learn.
"""
import copy

import numpy as np
import torch
import torch.nn as nn


class CurveMLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=128, depth=3):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CurveRegressor:
    """Standardises inputs/outputs, trains full-batch with Adam + early stopping."""

    def __init__(self, hidden=128, depth=3, lr=3e-3, weight_decay=1e-5,
                 max_epochs=3000, patience=300, seed=0):
        self.hidden, self.depth = hidden, depth
        self.lr, self.weight_decay = lr, weight_decay
        self.max_epochs, self.patience, self.seed = max_epochs, patience, seed
        self.model = None

    # ---- scaling helpers
    def _fx(self, X):
        return torch.tensor((X - self.x_mean) / self.x_std, dtype=torch.float32)

    def _fy(self, Y):
        return torch.tensor((Y - self.y_mean) / self.y_scale, dtype=torch.float32)

    def fit(self, X, Y, X_val, Y_val):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.x_mean, self.x_std = X.mean(0), X.std(0) + 1e-8
        self.y_mean = Y.mean(0)                    # mean curve
        self.y_scale = float(Y.std()) + 1e-8       # one global scale for all outputs

        xt, yt = self._fx(X), self._fy(Y)
        xv, yv = self._fx(X_val), self._fy(Y_val)

        self.model = CurveMLP(X.shape[1], Y.shape[1], self.hidden, self.depth)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=100)
        loss_fn = nn.MSELoss()

        best_val, best_state, wait = float("inf"), None, 0
        for epoch in range(self.max_epochs):
            self.model.train()
            opt.zero_grad()
            loss = loss_fn(self.model(xt), yt)
            loss.backward()
            opt.step()

            self.model.eval()
            with torch.no_grad():
                val = loss_fn(self.model(xv), yv).item()
            sched.step(val)
            if val < best_val - 1e-9:
                best_val, best_state, wait = val, copy.deepcopy(self.model.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.model.load_state_dict(best_state)
        self.best_val_loss = best_val
        self.epochs_run = epoch + 1
        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            out = self.model(self._fx(X)).numpy()
        return out * self.y_scale + self.y_mean