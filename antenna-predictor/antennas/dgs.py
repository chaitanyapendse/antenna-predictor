import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ID = "dgs"
NAME = "DGS Antenna"

RAW = np.array([
    [6.0, 128.0, 185],
    [4.0, 136.0, 293],
    [5.0, 78.0, 485],
    [4.0, 52.0, 680],
    [3.29, 40.78, 836],
    [3.19, 30.3, 1047],
    [2.0, 25.0, 1243],
    [2.0, 19.0, 1512],
    [2.0, 17.0, 1656],
    [2.0, 13.0, 1904],
    [1.5, 13.0, 2100],
    [1.4, 8.5, 2380],
    [1.0, 4.0, 2649],
    [1.0, 2.0, 2870],
])

SLOTX = RAW[:, 0]
SLOTY = RAW[:, 1]
FREQ = RAW[:, 2]
MIN_F = float(FREQ.min())
MAX_F = float(FREQ.max())
BASE_SCALES = np.array([80, 100, 100, 120])
DIM_LABELS = ["Patch Length (X)", "Patch Width (Y)", "Ground Length (X)", "Ground Width (Y)"]


def _features(f):
    return np.hstack(([f], BASE_SCALES * (905.0 / f)))


X_RAW = np.array([_features(f) for f in FREQ])
Y_RAW = np.column_stack((SLOTX, SLOTY))
X_MIN, X_MAX = X_RAW.min(axis=0), X_RAW.max(axis=0)
Y_MIN, Y_MAX = Y_RAW.min(axis=0), Y_RAW.max(axis=0)


def _norm(a, lo, hi):
    return (a - lo) / np.where((hi - lo) == 0, 1, hi - lo)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(5, 6)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(p=0.03)
        self.output = nn.Linear(6, 2)

    def forward(self, x):
        return self.output(self.dropout(self.activation(self.hidden(x))))


def _train():
    torch.manual_seed(0)
    model = Net()
    opt = optim.Adam(model.parameters(), lr=0.025, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    x = torch.tensor(_norm(X_RAW, X_MIN, X_MAX), dtype=torch.float32)
    y = torch.tensor(_norm(Y_RAW, Y_MIN, Y_MAX), dtype=torch.float32)
    model.train()
    for _ in range(2000):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    return model


MODEL = _train()


def _slot_y(f):
    order = np.argsort(FREQ)
    fr, sy = FREQ[order], SLOTY[order]
    if f < fr[0]:
        pred = sy[0] + (sy[1] - sy[0]) / (fr[1] - fr[0]) * (f - fr[0])
    elif f > fr[-1]:
        pred = sy[-1] + (sy[-1] - sy[-2]) / (fr[-1] - fr[-2]) * (f - fr[-1])
    else:
        pred = np.interp(f, fr, sy)
    return max(0.1, float(pred))


def info():
    return {
        "id": ID,
        "name": NAME,
        "min_freq": MIN_F,
        "max_freq": MAX_F,
        "unit": "MHz",
    }


def predict(f):
    vec = BASE_SCALES * (905.0 / f)
    x = torch.tensor(_norm(_features(f).reshape(1, -1), X_MIN, X_MAX), dtype=torch.float32)
    with torch.no_grad():
        out = MODEL(x).numpy() * (Y_MAX - Y_MIN) + Y_MIN
    slotx = max(0.1, float(out[0, 0]))
    sloty = _slot_y(f)
    params = [{"label": DIM_LABELS[i], "value": round(float(v), 4)} for i, v in enumerate(vec)]
    params.append({"label": "SlotX", "value": round(slotx, 4)})
    params.append({"label": "SlotY", "value": round(sloty, 4)})
    return {
        "params": params,
        "extrapolated": bool(f < MIN_F or f > MAX_F),
    }