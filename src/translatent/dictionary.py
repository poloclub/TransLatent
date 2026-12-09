"""A sparse dictionary of features in the frame, trained on all models' states at once."""
import itertools

import torch


class Dictionary:
    """A TopK sparse autoencoder: k features are active on each input.

    encode: f = TopK(relu((u - b) @ We.T + c)), decode: u = b + f @ Wd. Decoder rows have norm 1.
    """

    def __init__(self, We, Wd, b, c, k=16, info=None):
        self.We, self.Wd, self.b, self.c, self.k = We, Wd, b, c, k
        self.info = dict(info or {})          # what it was trained on, feature labels and so on

    @property
    def size(self):
        return self.Wd.shape[0]

    def preactivations(self, u):
        return (u.float() - self.b.to(u.device)) @ self.We.to(u.device).T + self.c.to(u.device)

    def encode(self, u):
        """Feature activations (n, size) for inputs u (n, K)."""
        pre = self.preactivations(u)
        v, i = pre.topk(self.k, dim=1)
        return torch.zeros_like(pre).scatter_(1, i, v.relu())

    def decode(self, f):
        return self.b.to(f.device) + f @ self.Wd.to(f.device)

    def to(self, device):
        self.We, self.Wd, self.b, self.c = (x.to(device) for x in (self.We, self.Wd, self.b, self.c))
        return self

    def save(self, path):
        torch.save(dict(sae=dict(We=self.We, Wd=self.Wd, b=self.b, c=self.c), k=self.k, info=self.info), path)

    @classmethod
    def load(cls, path, k=16):
        d = torch.load(path, map_location="cpu", weights_only=True)
        s = d["sae"]
        return cls(s["We"].float(), s["Wd"].float(), s["b"].float(), s["c"].float(), d.get("k", k), d.get("info"))


def _moments(x, chunk=65536):
    """Mean and total variance of the rows of x, accumulated in float64 so x can stay in a low precision."""
    total = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
    squares = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
    for i in range(0, len(x), chunk):
        rows = x[i:i + chunk].double()
        total += rows.sum(0)
        squares += (rows ** 2).sum(0)
    mean = total / len(x)
    variance = (squares - len(x) * mean ** 2) / (len(x) - 1)
    return mean.float(), float(variance.sum())


def train_topk(x, size, k=16, epochs=40, batch=2048, lr=5e-4, seed=0, bias_rows=None, revive=True, silent_steps=300,
               min_silent=16, revive_k=64, device=None):
    """Train a dictionary on inputs x (n, K), the states of every model stacked together. x may be bfloat16.

    Adam with a 200-step warmup and a linear decay to a tenth. The loss is the squared error divided by the total
    variance of x. With revive, once at least min_silent features have been silent for silent_steps steps, up to revive_k
    of them are pushed to reconstruct the remaining error (a small auxiliary loss). The bias starts at the mean of x, or of its first bias_rows rows.
    The same seed gives the same initialization and the same order of batches.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = x.to(device)
    g = torch.Generator().manual_seed(seed)
    wd = torch.randn(size, x.shape[1], generator=g)
    wd = (wd / wd.norm(dim=1, keepdim=True)).to(device)
    start, variance = _moments(x)
    if bias_rows is not None:
        start = x[:bias_rows].float().mean(0)
    p = {"Wd": wd.clone(), "We": wd.clone(), "b": start.clone(), "c": torch.zeros(size, device=device)}
    for v in p.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(p.values(), lr=lr)
    n_batches = len(x) // batch
    steps = epochs * n_batches
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * max(0.1, 1 - s / steps))
    silent = torch.zeros(size, device=device)
    d = Dictionary(p["We"], p["Wd"], p["b"], p["c"], k)

    with torch.enable_grad():
        for _ in range(epochs):
            perm = torch.randperm(len(x), generator=g).to(device)
            for i in range(n_batches):
                u = x[perm[i * batch:(i + 1) * batch]].float()
                pre = d.preactivations(u)
                v, j = pre.topk(k, dim=1)
                f = torch.zeros_like(pre).scatter_(1, j, v.relu())
                err = u - d.decode(f)
                loss = (err ** 2).sum(1).mean() / variance
                dead = silent > silent_steps
                if revive and dead.sum() >= min_silent:
                    # let silent features reconstruct what the live ones missed
                    v, j = pre.masked_fill(~dead[None], -1e9).topk(min(revive_k, int(dead.sum())), dim=1)
                    aux = torch.zeros_like(pre).scatter_(1, j, v.relu()) @ p["Wd"]
                    loss = loss + ((err.detach() - aux) ** 2).sum(1).mean() / variance / 32
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    p["Wd"] /= p["Wd"].norm(dim=1, keepdim=True)
                    silent = torch.where((f > 0).any(0), torch.zeros_like(silent), silent + 1)
    return Dictionary(*(p[n].detach() for n in ("We", "Wd", "b", "c")), k)


def correlation(a, b):
    """Pearson correlation of matching columns of a and b."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-9)


def shared_features(activations, r=0.7, min_firings=20):
    """Which features every model shares.

    activations: {model: (n_windows, size)} activations of the same windows (use held-out windows).
    A feature is counted when it fires on at least min_firings windows (mean over models). It is shared when its
    activations correlate at r or more between every pair of models.
    Returns dict(counted, shared, weakest) with boolean masks and each feature's weakest pairwise correlation.
    """
    acts = list(activations.values())
    weakest = torch.stack([correlation(a, b) for a, b in itertools.combinations(acts, 2)]).min(0).values
    counted = torch.stack([(a > 0).float().sum(0) for a in acts]).mean(0) >= min_firings
    return dict(counted=counted, shared=counted & (weakest >= r), weakest=weakest)
