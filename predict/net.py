import torch.nn as nn
import torch.nn.functional as F

class BottleneckBlock(nn.Module):
    def __init__(self, in_features, bottleneck_features, dropout=0.1):
        super().__init__()
        self.norm = nn.BatchNorm1d(in_features)
        self.down = nn.Linear(in_features, bottleneck_features)
        self.up = nn.Linear(bottleneck_features, in_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = F.silu(self.down(x))
        x = self.dropout(x)
        x = self.up(x)
        out = residual + x
        return out


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(41, 256)
        self.res = nn.Sequential(
            BottleneckBlock(256, 64, dropout=0.1),
            BottleneckBlock(256, 64, dropout=0.1),
            BottleneckBlock(256, 64, dropout=0.1),
        )
        self.norm_final = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 3)

    def forward(self, x):
        x = F.silu(self.fc1(x))
        x = self.res(x)
        x = self.norm_final(x)
        x = self.fc2(x).view(-1, 3)
        return x[:, 0:1], x[:, 1:2], x[:, 2:3]

