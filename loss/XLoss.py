import torch
import torch.nn as nn

class XLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        loss = nn.CrossEntropyLoss()

        return loss(input, target)