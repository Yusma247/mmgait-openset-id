"""Template for your own architecture. In Colab, the notebook cell "Your own architecture"
writes this to code/model_custom.py; edit it there and train with --arch custom.

Contract: CustomNet(emb_dim, cin) takes x of shape (B, T=30, N=64, cin) and returns an
L2-normalised (B, emb_dim) embedding. cin is 4/5/6 for variants 0/1-2... (see mp_data.CHANNELS).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import FrameEncoder, TemporalBlock      # reuse the existing parts if you like


class CustomNet(nn.Module):
    def __init__(self, emb_dim=128, cin=5):
        super().__init__()
        self.frame = FrameEncoder(cin, (32, 64, 128))
        self.temporal = nn.Sequential(TemporalBlock(128, 1), TemporalBlock(128, 2), TemporalBlock(128, 4))
        self.head = nn.Sequential(nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
                                  nn.Dropout(0.2), nn.Linear(256, emb_dim))

    def forward(self, x):                            # x: (B, T, N, C)
        B, T, N, C = x.shape
        f = self.frame(x.reshape(B * T, N, C)).reshape(B, T, -1).transpose(1, 2)   # (B, F, T)
        f = self.temporal(f)
        return F.normalize(self.head(torch.cat([f.mean(2), f.max(2).values], 1)), dim=1)
