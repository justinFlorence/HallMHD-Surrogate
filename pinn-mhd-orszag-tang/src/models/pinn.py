# src/models/pinn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers=5, hidden_dim=128, activation=nn.Tanh):
        super(PINN, self).__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(activation())

        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(activation())

        layers.append(nn.Linear(hidden_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
