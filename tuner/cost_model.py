# A small neural network that learns: settings -> run time.
# If it is good, the tuner can ask it instead of running every config.
import math

import torch
from torch import nn

TILE_VALUES = [16, 32, 64, 128]


def features(cfg):
    """turn one config (a dict) into a list of numbers for the network"""
    return [
        math.log2(cfg["ti"]),
        math.log2(cfg["tj"]),
        math.log2(cfg["tk"]),
        float(cfg["order"]),
        math.log2(cfg["unroll"]),
        float(cfg["simd"]),
        math.log2(cfg["threads"]),
    ]


class CostModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train(configs, times_ms, epochs=400, seed=0):
    """train on measured configs. We predict log(time) because times vary a lot."""
    torch.manual_seed(seed)
    x = torch.tensor([features(c) for c in configs], dtype=torch.float32)
    y = torch.tensor([math.log(t) for t in times_ms], dtype=torch.float32)

    model = CostModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
    return model


def predict(model, configs):
    """predicted time in ms for each config"""
    x = torch.tensor([features(c) for c in configs], dtype=torch.float32)
    with torch.no_grad():
        return [math.exp(v) for v in model(x).tolist()]
