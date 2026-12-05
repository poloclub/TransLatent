"""Fit a frame with no paired text: each model reads its own documents.

The rotations start from the mean states of a few token strings that two tokenizers both produce. They are then
refined by matching the distributions of states: optimal transport (Sinkhorn) between minibatches of two models in
the current frame, then Procrustes against the matched points. With no pairs to score on, the seed to keep is the one
with the lowest transport cost on held-out states.
"""
import itertools

import numpy as np
import torch

from .frame import Frame, polar, units


def sinkhorn(cost, eps=0.02, iters=100):
    """Entropic optimal transport plan between two uniform distributions."""
    n, m = cost.shape
    f = torch.zeros(n, device=cost.device)
    g = torch.zeros(m, device=cost.device)
    k = -cost / eps
    for _ in range(iters):
        f = -np.log(n) - torch.logsumexp(k + g[None], 1)
        g = -np.log(m) - torch.logsumexp(k + f[:, None], 0)
    return torch.exp(k + f[:, None] + g[None])


def transport_cost(x, q):
    """Mean over pairs of models of the transport cost between their states in the frame."""
    total = []
    for a, b in itertools.combinations(x, 2):
        c = 1 - (x[a] @ q[a]) @ (x[b] @ q[b]).T
        total.append(float((sinkhorn(c) * c).sum()))
    return float(np.mean(total))


def _string_means(x, strings, min_count=5):
    """Mean state per token string, for strings seen at least min_count times."""
    labels = np.asarray(strings)
    uniq, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    sums = torch.zeros(len(uniq), x.shape[1], device=x.device).index_add_(0, torch.from_numpy(inv).to(x.device), x)
    return {s: (sums[j] / cnt[j], int(cnt[j])) for j, s in enumerate(uniq.tolist()) if s and cnt[j] >= min_count}


def fit_unpaired(states, strings, gains=None, seed=0, anchors=10, iters=500, batch=8000, n_fit=200000, n_heldout=8000,
                 power=0.5, reference=None, device=None):
    """Fit a frame from unpaired states.

    states: {model: (n, d)} states of each model on its own documents.
    strings: {model: sequence of n strings}, the decoded input token at each position ('' for tokens to ignore).
    gains: optional normalization gains, as for fit_frame.
    Returns (frame, held-out transport cost).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    models = list(states)
    gains = gains or {}
    rng = np.random.default_rng(0)
    x, heldout, mean, t, n, means = {}, {}, {}, {}, {}, {}
    with torch.no_grad():
        for m in models:
            s = states[m]
            sel = torch.from_numpy(rng.permutation(len(s))[: n_fit + n_heldout])
            sample = s[:: max(1, len(s) // 400000)].float().to(device)
            mean[m] = sample.mean(0)
            t[m] = units((sample - mean[m]).std(0), gains[m].to(device) if m in gains else None, power)
            z = (s[sel].float().to(device) - mean[m]) * t[m]
            n[m] = float(z.norm(dim=1).mean())
            z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-6)
            x[m], heldout[m] = z[:n_fit], z[n_fit:]
            means[m] = _string_means(x[m], [strings[m][i] for i in sel[:n_fit].tolist()])

        width = max(v.shape[1] for v in x.values())
        reference = reference or next(m for m in models if x[m].shape[1] == width)
        r = np.random.default_rng(100 + seed)
        q = {reference: torch.eye(width, device=device)}
        for m in models:
            if m == reference:
                continue
            # start: Procrustes on the mean states of a few token strings both tokenizers produce
            common = sorted(set(means[m]) & set(means[reference]))
            keys = [common[i] for i in r.choice(len(common), anchors, replace=False)]
            w = torch.tensor([np.sqrt(min(means[m][k][1], means[reference][k][1])) for k in keys],
                             device=device, dtype=torch.float32)[:, None]
            a = torch.stack([means[m][k][0] for k in keys]) * w
            b = torch.stack([means[reference][k][0] for k in keys]) * w
            q[m] = polar(a.T @ b)

        moments = {}
        for _ in range(iters):
            xs = {m: x[m][torch.randint(len(x[m]), (batch,), device=device)] for m in models}
            for a, b in itertools.combinations(models, 2):
                plan = sinkhorn(1 - (xs[a] @ q[a]) @ (xs[b] @ q[b]).T)
                step = xs[a].T @ plan @ xs[b]
                moments[a, b] = step if (a, b) not in moments else 0.9 * moments[a, b] + 0.1 * step
            for m in models:
                if m != reference:
                    q[m] = polar(sum((moments[m, o] if (m, o) in moments else moments[o, m].T) @ q[o]
                                     for o in models if o != m))
        cost = transport_cost(heldout, q)

    read = {m: (t[m][:, None] * q[m] / n[m]).cpu() for m in models}
    write = {m: (n[m] * q[m].T / t[m][None, :]).cpu() for m in models}
    info = dict(units="gain" if gains else "std", power=power, paired_text=False, seed=seed, heldout_cost=cost)
    return Frame({m: v.cpu() for m, v in mean.items()}, read, write, info=info), cost
