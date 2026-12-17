import torch
from torch import nn


class FC_Network(nn.Module):
    def __init__(self, num_cla, input_dim=1024):
        super().__init__()
        self.func1 = nn.Linear(input_dim, 256)
        self.func2 = nn.Linear(256, 128)
        self.func3 = nn.Linear(128, 64)
        self.func4 = nn.Linear(64, num_cla)
        self.act = nn.Sigmoid()

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        x = self.act(self.func1(x))
        x = self.act(self.func2(x))
        x = self.act(self.func3(x))
        return self.func4(x)

    def predict(self, x):
        with torch.no_grad():
            return self(x).argmax(dim=1)
