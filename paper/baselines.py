"""Baselines the paper compares TransLatent against, shared by several experiments."""
import torch

PENALTIES = (0.01, 0.1, 1.0, 10.0)


class TokenRidge:
    """A linear map from one model's states to another's, fitted by ridge regression without storing the states.

    Add paired rows with add(x, y, val=...). solve() picks the penalty that does best on the validation rows, then
    refits on all rows. The penalty is relative: lam * trace(Cxx) / d.

        ridge = TokenRidge(d_in, d_out)
        for x, y, is_val in batches:
            ridge.add(x, y, val=is_val)
        ridge.solve()
        y_hat = ridge(x)
    """

    def __init__(self, d_in, d_out, device="cuda", penalties=PENALTIES):
        self.device, self.penalties = device, penalties
        zeros = lambda *shape: torch.zeros(*shape, device=device, dtype=torch.float64)
        self.stats = {split: dict(xx=zeros(d_in, d_in), xy=zeros(d_in, d_out), sx=zeros(d_in), sy=zeros(d_out),
                                  yy=zeros(()), n=0) for split in ("train", "val")}
        self.W = None

    def add(self, x, y, val=False):
        s = self.stats["val" if val else "train"]
        x, y = x.double(), y.double()
        s["xx"] += x.T @ x
        s["xy"] += x.T @ y
        s["sx"] += x.sum(0)
        s["sy"] += y.sum(0)
        s["yy"] += (y * y).sum()
        s["n"] += len(x)

    @staticmethod
    def _centred(s):
        n = s["n"]
        mx, my = s["sx"] / n, s["sy"] / n
        cxx = s["xx"] - n * mx[:, None] * mx[None]
        cxy = s["xy"] - n * mx[:, None] * my[None]
        return mx, my, cxx, cxy

    @staticmethod
    def _solve(cxx, cxy, lam):
        eye = torch.eye(len(cxx), device=cxx.device, dtype=cxx.dtype)
        return torch.linalg.solve(cxx + lam * cxx.trace() / len(cxx) * eye, cxy)

    @staticmethod
    def _r2(W, mx, my, s):
        """R^2 of y ~ my + (x - mx) W on the statistics s, from the sums alone."""
        n = s["n"]
        c = my - mx @ W                       # the prediction is x W + c
        rss = (s["yy"] + (W.T @ s["xx"] @ W).trace() + n * (c * c).sum()
               - 2 * (W.T @ s["xy"]).trace() - 2 * s["sy"] @ c + 2 * (s["sx"] @ W) @ c)
        mean_y = s["sy"] / n
        tss = s["yy"] - n * (mean_y * mean_y).sum()
        return float(1 - rss / tss)

    def solve(self):
        train, val = self.stats["train"], self.stats["val"]
        mx, my, cxx, cxy = self._centred(train)
        if val["n"] > 0:
            scores = [self._r2(self._solve(cxx, cxy, lam), mx, my, val) for lam in self.penalties]
            best = max(range(len(scores)), key=scores.__getitem__)
            self.lam, self.val_r2 = self.penalties[best], scores[best]
        else:
            self.lam, self.val_r2 = self.penalties[len(self.penalties) // 2], float("nan")
        # refit on training and validation rows together
        both = {k: train[k] + val[k] for k in ("xx", "xy", "sx", "sy", "yy", "n")}
        mx, my, cxx, cxy = self._centred(both)
        self.mx, self.my = mx.float(), my.float()
        self.W = self._solve(cxx, cxy, self.lam).float()
        self.stats = None
        return self

    def __call__(self, x):
        return self.my + (x.float() - self.mx) @ self.W


def train_crosscoder(z, variance, size, k=16, epochs=40, batch=2048, lr=5e-4, seed=0):
    """A crosscoder: one set of latents, an encoder and a decoder per model, trained with no shared frame.

    z: (n, models, d) states of every model for the same windows. variance: (models,) total variance of each model.
    Latents a = TopK(sum over models of enc_m(x_m)), and each model is reconstructed as dec_m(a). The loss is the sum
    over models of the squared error divided by that model's variance. Decoder rows have norm 1 jointly over models.
    Returns dict(We, Wd, b, c) with We and Wd of shape (size, models, d).
    """
    g = torch.Generator().manual_seed(seed)
    wd = torch.randn(size, z.shape[1], z.shape[2], generator=g)
    wd = (wd / wd.flatten(1).norm(dim=1)[:, None, None]).to(z.device)
    p = {"Wd": wd.clone(), "We": wd.clone(), "b": z.mean(0).clone(), "c": torch.zeros(size, device=z.device)}
    for v in p.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(p.values(), lr=lr)
    n_batches = len(z) // batch
    steps = epochs * n_batches
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * max(0.1, 1 - s / steps))
    with torch.enable_grad():
        for _ in range(epochs):
            perm = torch.randperm(len(z), generator=g).to(z.device)
            for i in range(n_batches):
                u = z[perm[i * batch:(i + 1) * batch]]
                pre = torch.einsum("bmd,smd->bs", u - p["b"], p["We"]) + p["c"]
                v, j = pre.topk(k, dim=1)
                f = torch.zeros_like(pre).scatter_(1, j, v.relu())
                recon = p["b"] + torch.einsum("bs,smd->bmd", f, p["Wd"])
                loss = (((u - recon) ** 2).sum(2).mean(0) / variance).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    p["Wd"] /= p["Wd"].flatten(1).norm(dim=1)[:, None, None]
    return {k_: v.detach() for k_, v in p.items()}


def topk(pre, k=16):
    v, i = pre.topk(k, dim=1)
    return torch.zeros_like(pre).scatter_(1, i, v.relu())
