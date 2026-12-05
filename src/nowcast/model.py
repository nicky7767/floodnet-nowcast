"""Step 4: radar-sequence encoder + sensor features, two heads (flood prob, peak depth) per horizon.

Encoders: '3dcnn' (default, fast) or 'convlstm'.
Sensor identity: a learned embedding, but 20% of the time during training (and always for unseen
sensors) it is replaced with a shared 'unknown' slot, so the model must also work from static
features alone. That is what the held-out-sensor test measures.
"""
import torch, torch.nn as nn

N_STATIC = 5  # lat, lon, low_pt, depth_now, low_pt_missing


class CNN3D(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        def blk(i, o, s): return nn.Sequential(nn.Conv3d(i, o, 3, stride=s, padding=1), nn.BatchNorm3d(o), nn.GELU())
        self.net = nn.Sequential(blk(1, c, (1, 2, 2)), blk(c, c, 1), blk(c, 2 * c, 2), blk(2 * c, 2 * c, 1),
                                 blk(2 * c, 4 * c, 2), blk(4 * c, 4 * c, 2))
        self.out_dim = 4 * c * 2  # global avg + center pixel

    def forward(self, x):  # x: (B, T, H, W)
        z = self.net(x.unsqueeze(1))[:, :, -1]  # last time step: (B, C, h, w)
        ctr = z[:, :, z.shape[2] // 2, z.shape[3] // 2]
        return torch.cat([z.mean((2, 3)), ctr], 1)


class ConvLSTMCell(nn.Module):
    def __init__(self, i, h):
        super().__init__(); self.h = h; self.conv = nn.Conv2d(i + h, 4 * h, 3, padding=1)

    def forward(self, x, state):
        hx, cx = state
        i, f, o, g = self.conv(torch.cat([x, hx], 1)).chunk(4, 1)
        cx = torch.sigmoid(f) * cx + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(cx), cx


class ConvLSTMEnc(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, c, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(c, c, 3, stride=2, padding=1), nn.GELU())  # 64 -> 16
        self.cell = ConvLSTMCell(c, 2 * c); self.out_dim = 2 * c * 2

    def forward(self, x):
        B, T, H, W = x.shape
        f = self.stem(x.reshape(B * T, 1, H, W)).reshape(B, T, -1, H // 4, W // 4)
        h = torch.zeros(B, self.cell.h, H // 4, W // 4, device=x.device); c = torch.zeros_like(h)
        for t in range(T):
            h, c = self.cell(f[:, t], (h, c))
        return torch.cat([h.mean((2, 3)), h[:, :, H // 8, W // 8]], 1)


class FloodNowcaster(nn.Module):
    def __init__(self, n_sensors, n_horizons=3, encoder="3dcnn", emb_dim=16, p_unknown=0.2):
        super().__init__()
        self.enc = CNN3D() if encoder == "3dcnn" else ConvLSTMEnc()
        self.emb = nn.Embedding(n_sensors + 1, emb_dim)  # index 0 = unknown sensor
        self.p_unknown = p_unknown
        d = self.enc.out_dim + emb_dim + N_STATIC
        self.trunk = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.GELU())
        self.cls = nn.Linear(128, n_horizons)  # logits: flood within h
        self.reg = nn.Linear(128, n_horizons)  # log1p(peak inches), trained on positives only

    def forward(self, radar, static, sid):
        if self.training and self.p_unknown > 0:
            sid = torch.where(torch.rand_like(sid, dtype=torch.float) < self.p_unknown, torch.zeros_like(sid), sid)
        z = self.trunk(torch.cat([self.enc(radar), self.emb(sid), static], 1))
        return self.cls(z), self.reg(z)
