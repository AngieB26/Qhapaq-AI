"""Qhapaq AI · modelo final v12 (solo inferencia).
Entrada: GFS (horas, 17, 13, 4) con variables [RH, T(K), U, V] y la lista de horas 'AAAAMMDDHH' (UTC).
Salida: (horas, 70, 35, 4) en la grilla de 3 km, mismas variables y unidades."""
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())

class UNetDown(nn.Module):
    def __init__(self, grid, sfeat, w=64, nl=3):
        super().__init__()
        self.nl = nl
        self.register_buffer('grid', grid); self.register_buffer('sfeat', sfeat)
        self.coarse = _block(4 * nl + 2, w)
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        cin = w + 4 * nl + sfeat.shape[1] + 8 + 2
        self.e1, self.e2, self.e3, self.b = _block(cin, w), _block(w, 2 * w), _block(2 * w, 4 * w), _block(4 * w, 4 * w)
        self.u3, self.d3 = nn.ConvTranspose2d(4 * w, 4 * w, 2, stride=2), _block(8 * w, 2 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(2 * w, 2 * w, 2, stride=2), _block(4 * w, w)
        self.u1, self.d1 = nn.ConvTranspose2d(w, w, 2, stride=2), _block(2 * w, w)
        self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x, h):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 4 * self.nl, 17, 13)
        ang = 2 * np.pi * h / 24
        hs = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        c = self.coarse(torch.cat([x, hs.expand(B, 2, 17, 13)], 1))
        g = self.grid.expand(B, -1, -1, -1)
        f = torch.cat([F.grid_sample(c, g, align_corners=True), F.grid_sample(x, g, align_corners=True),
                       self.sfeat.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1), hs.expand(B, 2, 70, 35)], 1)
        f = F.pad(f, (0, 5, 0, 2), mode='replicate')
        e1 = self.e1(f); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2)); b = self.b(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1)); d2 = self.d2(torch.cat([self.u2(d3), e2], 1)); d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)[:, :, :70, :35].permute(0, 2, 3, 1)

hour = lambda t: np.array([int(k[-2:]) for k in t])

def windows_lags(X, t, lags):
    ts = pd.to_datetime(list(t), format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(k - pd.Timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out

class QhapaqModelo:
    def __init__(self, ruta):
        ck = torch.load(ruta, map_location='cpu', weights_only=False)
        self.ck = ck; st = ck['stats']
        self.mu_x, self.sd_x = st['mu_x'].float().numpy(), st['sd_x'].float().numpy()
        self.clim, self.asd = st['clim'].float().numpy(), st['anom_sd'].float().numpy()
        self.w_mezcla = np.array(ck['w_mezcla'], np.float32)          # peso de la U-Net por variable [RH,T,U,V]
        self.nets = []
        for m, sd in zip(ck['members'], ck['state_dicts']):
            sd = {k: v.float() for k, v in sd.items()}
            net = UNetDown(sd['grid'], sd['sfeat'], m['width'], len(m['lags'])); net.load_state_dict(sd); net.eval()
            self.nets.append((m['lags'], net))
        self.R = {k: v.float().numpy() for k, v in ck['ridge'].items()}; self.rc = ck['ridge_cfg']

    def unet(self, X, t, bs=64):
        h = hour(t); outs = []
        for lags, net in self.nets:
            W = windows_lags(X, t, lags); res = []
            with torch.no_grad():
                for s in range(0, len(W), bs):
                    x = torch.tensor((W[s:s + bs] - self.mu_x) / self.sd_x, dtype=torch.float32)
                    hh = torch.tensor(h[s:s + bs], dtype=torch.float32)
                    res.append(net(x, hh).numpy())
            outs.append(np.concatenate(res) * self.asd + self.clim[h])
        return np.mean(outs, 0)

    def ridge(self, X, t):
        R, lags = self.R, self.rc['lags']; h = hour(t)
        Wx = windows_lags(X, t, lags)
        hl = (h[:, None] - np.array(lags)[None]) % 24
        A = ((Wx - R['xclim'][hl]).reshape(len(Wx), -1) - R['mu']) / R['sd']
        ang = 2 * np.pi * h / 24
        D = np.hstack([A @ R['P'], np.sin(ang)[:, None], np.cos(ang)[:, None], np.ones((len(A), 1))])
        return (D @ R['W']).reshape(len(t), 70, 35, 4) + R['clim'][h]

    def predecir(self, X, t):
        X = np.asarray(X, np.float32); pu, pr = self.unet(X, t), self.ridge(X, t)
        P = self.w_mezcla * pu + (1 - self.w_mezcla) * pr
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        return P, pu, pr
