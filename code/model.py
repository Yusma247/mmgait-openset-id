"""PointNet frame encoder + dilated temporal CNN + L2-normalised embedding, ArcFace head."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameEncoder(nn.Module):
    """Shared per-point MLP then max-pool over points. Permutation invariant."""

    def __init__(self, cin=4, widths=(32, 64, 128)):
        super().__init__()
        layers, c = [], cin
        for w in widths:
            layers += [nn.Conv1d(c, w, 1, bias=False), nn.BatchNorm1d(w), nn.ReLU(inplace=True)]
            c = w
        self.net = nn.Sequential(*layers)
        self.out_dim = c

    def forward(self, x):                # x: (B*T, N, C)
        x = x.transpose(1, 2)            # (B*T, C, N)
        x = self.net(x)
        return x.max(dim=2).values       # (B*T, F)


class TemporalBlock(nn.Module):
    def __init__(self, c, dilation):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x):
        return F.relu(x + self.bn(self.conv(x)))


class GaitNet(nn.Module):
    def __init__(self, emb_dim=128, widths=(32, 64, 128), dilations=(1, 2, 4), cin=4):
        super().__init__()
        self.frame = FrameEncoder(cin, widths)
        c = self.frame.out_dim
        self.temporal = nn.Sequential(*[TemporalBlock(c, d) for d in dilations])
        self.head = nn.Sequential(nn.Linear(2 * c, 256), nn.BatchNorm1d(256),
                                  nn.ReLU(inplace=True), nn.Dropout(0.2),
                                  nn.Linear(256, emb_dim))

    def forward(self, x):                # x: (B, T, N, C)
        B, T, N, C = x.shape
        f = self.frame(x.reshape(B * T, N, C)).reshape(B, T, -1).transpose(1, 2)
        f = self.temporal(f)             # (B, F, T)
        z = torch.cat([f.mean(2), f.max(2).values], 1)
        return F.normalize(self.head(z), dim=1)


class ArcFace(nn.Module):
    """Additive angular margin. Gives a metric space where cosine to a class
    prototype is directly usable as an open-set score."""

    def __init__(self, emb_dim, n_classes, scale=16.0, margin=0.25):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        self.scale, self.margin = scale, margin
        self.smooth = 0.0                # label smoothing (regularisation)
        self.mode = "arc"                # "arc": angular margin (ArcFace); "cos": additive cosine margin (CosFace)

    def cosine(self, z):
        return z @ F.normalize(self.W, dim=1).t()

    def forward(self, z, y):
        cos = self.cosine(z).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos)
        oh = F.one_hot(y, self.W.shape[0]).float()
        if self.mode == "cos":
            return F.cross_entropy(self.scale * torch.where(oh.bool(), cos - self.margin, cos), y, label_smoothing=self.smooth)
        # cos(theta + m) stops decreasing once theta + m > pi, which rewards pushing an
        # embedding to the far side of every prototype (input-independent collapse,
        # loss stuck at log(1 + (C-1) exp(-s(1 - cos m)))). Past that point use the
        # usual monotonic fallback cos(theta) - m sin(m); identical below it.
        tgt = torch.where(theta + self.margin < math.pi, torch.cos(theta + self.margin),
                          cos - self.margin * math.sin(self.margin))
        logits = torch.where(oh.bool(), tgt, cos)
        return F.cross_entropy(self.scale * logits, y, label_smoothing=self.smooth)


# ---------------------------------------------------------------------------------
# Architecture variants for the multi-person screen (mp_train.py --arch).
# All map (B, T, N, C) -> L2-normalised (B, emb). "pointnet-tcn" is GaitNet itself.
#   frame encoders : pointnet  (per-point MLP + max; TCPCN / most radar gait work)
#                    edgeconv  (DGCNN-style: each point sees its k nearest neighbours
#                               in xyz, so local body shape survives; HDNet's spatial GNN)
#   temporal       : tcn (dilated residual conv), gru (bidirectional; PGGait / SRPNet),
#                    transformer (2 layers, learned positions; Electronics 2023)
# ---------------------------------------------------------------------------------
class EdgeConvEncoder(nn.Module):
    def __init__(self, cin=4, widths=(32, 64, 128), k=8, skip_copies=False):
        super().__init__()
        self.k, self.skip_copies = k, skip_copies
        self.layers = nn.ModuleList()
        c = cin
        for w in widths:
            self.layers.append(nn.Sequential(nn.Conv2d(2 * c, w, 1, bias=False),
                                             nn.BatchNorm2d(w), nn.ReLU(inplace=True)))
            c = w
        self.out_dim = c

    def forward(self, x):                # x: (B*T, N, C)
        k = min(self.k, x.shape[1])
        d = torch.cdist(x[..., :3], x[..., :3])
        if self.skip_copies:             # frames are padded by repeating real points: don't pick
            d = d.masked_fill(d < 1e-6, 1e6)   # exact copies (or itself) as "neighbours"
        idx = d.topk(k, dim=-1, largest=False).indices                                    # (BT,N,k)
        h = x.transpose(1, 2)            # (BT, C, N)
        for layer in self.layers:
            BT, C, N = h.shape
            nb = h.gather(2, idx.reshape(BT, 1, N * k).expand(-1, C, -1)).reshape(BT, C, N, k)
            ctr = h.unsqueeze(-1).expand(-1, -1, -1, k)
            h = layer(torch.cat([ctr, nb - ctr], 1)).max(-1).values
        return h.max(dim=2).values       # (BT, F)


class _TCN(nn.Module):
    def __init__(self, c, dilations=(1, 2, 4)):
        super().__init__()
        self.net = nn.Sequential(*[TemporalBlock(c, d) for d in dilations])
        self.out_dim = 2 * c

    def forward(self, f):                # f: (B, T, F)
        f = self.net(f.transpose(1, 2))
        return torch.cat([f.mean(2), f.max(2).values], 1)


class _GRU(nn.Module):
    def __init__(self, c, hidden=128):
        super().__init__()
        self.rnn = nn.GRU(c, hidden, batch_first=True, bidirectional=True)
        self.out_dim = 4 * hidden

    def forward(self, f):
        h, _ = self.rnn(f)               # (B, T, 2H)
        return torch.cat([h.mean(1), h.max(1).values], 1)


class _Transformer(nn.Module):
    def __init__(self, c, max_len=64, layers=2, heads=4):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, c))
        enc = nn.TransformerEncoderLayer(c, heads, 2 * c, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.out_dim = 2 * c

    def forward(self, f):
        h = self.enc(f + self.pos[:, :f.shape[1]])
        return torch.cat([h.mean(1), h.max(1).values], 1)


class GaitNetX(nn.Module):
    def __init__(self, frame="edgeconv", temporal="tcn", emb_dim=128, cin=4, widths=(32, 64, 128)):
        super().__init__()
        self.frame = (EdgeConvEncoder(cin, widths, skip_copies=(frame == "edgeconvdd"))
                      if frame.startswith("edgeconv") else FrameEncoder(cin, widths))
        c = self.frame.out_dim
        self.temporal = {"tcn": _TCN, "gru": _GRU, "transformer": _Transformer}[temporal](c)
        self.head = nn.Sequential(nn.Linear(self.temporal.out_dim, 256), nn.BatchNorm1d(256),
                                  nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, emb_dim))

    def forward(self, x):                # x: (B, T, N, C)
        B, T, N, C = x.shape
        f = self.frame(x.reshape(B * T, N, C)).reshape(B, T, -1)
        return F.normalize(self.head(self.temporal(f)), dim=1)


ARCHS = ("pointnet-tcn", "pointnet-gru", "pointnet-transformer",
         "edgeconv-tcn", "edgeconv-gru", "edgeconv-transformer", "edgeconvdd-tcn", "custom")


def build_net(arch="pointnet-tcn", emb_dim=128, cin=4):
    if arch == "pointnet-tcn":
        return GaitNet(emb_dim=emb_dim, cin=cin)
    if arch == "custom":
        # your own network: code/model_custom.py must define CustomNet(emb_dim, cin)
        # mapping (B, T, N, cin) -> L2-normalised (B, emb_dim). Written from the Colab notebook.
        import importlib
        return importlib.import_module("model_custom").CustomNet(emb_dim=emb_dim, cin=cin)
    frame, temporal = arch.split("-")
    return GaitNetX(frame, temporal, emb_dim=emb_dim, cin=cin)
