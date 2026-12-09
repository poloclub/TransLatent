"""The shared frame: one mean, one change of units, one scale and one rotation per model.

A model's state h (width d) enters the frame as u = (h - mean) @ read and leaves it as h = mean + u @ write, where
    read  = diag(t) @ Q / n        (d x K)
    write = n * Q.T @ diag(1 / t)  (K x d)
t is a per-coordinate change of units, n a scale and Q a d x K matrix. K is the frame's width (4,096 in the paper).
Q has orthonormal rows when d <= K, and the model sits in a subspace of the frame. A wider model has orthonormal
columns and is compressed into the frame.
"""
import itertools

import numpy as np
import torch

from .align_text import pair_positions

FORMAT = "translatent-frame"


class Frame:
    """Read and write maps between several models and one shared space."""

    def __init__(self, mean, read, write, layers=None, info=None):
        self.mean = {m: v.float() for m, v in mean.items()}
        self.read_maps = {m: v.float() for m, v in read.items()}
        self.write_maps = {m: v.float() for m, v in write.items()}
        self.layers = dict(layers or {})
        self.info = dict(info or {})

    @property
    def models(self):
        return list(self.read_maps)

    @property
    def width(self):
        return next(iter(self.read_maps.values())).shape[1]

    def layer(self, model):
        """The block whose output this frame reads for the model."""
        return self.layers[model]

    def read(self, model, h):
        """Frame coordinates of states h (..., d) of a model."""
        return (h.float() - self._on(self.mean[model], h)) @ self._on(self.read_maps[model], h)

    def write(self, model, u):
        """States of a model for frame coordinates u (..., K)."""
        return self._on(self.mean[model], u) + u.float() @ self._on(self.write_maps[model], u)

    def translate(self, source, target, h):
        """States of the target model for states h of the source model."""
        return self.write(target, self.read(source, h))

    def read_direction(self, model, v):
        """Frame coordinates of a direction v (..., d) in a model's states. Unlike read, no mean is taken off."""
        return v.float() @ self._on(self.read_maps[model], v)

    def write_direction(self, model, u):
        """A direction in a model's states for a direction u (..., K) in the frame."""
        return u.float() @ self._on(self.write_maps[model], u)

    def translate_direction(self, source, target, v):
        """A direction in the target's states for a direction v (..., d) in the source's, such as a steering vector or
        a difference of means. Directions move with the maps alone: the means cancel."""
        return self.write_direction(target, self.read_direction(source, v))

    def translate_probe(self, source, target, weight, bias=0.0):
        """A linear probe of the source model, rewritten for the target model.

        weight: (d,) or (d, classes) with score = h @ weight + bias on the source's states. Returns (weight, bias) for
        the target such that its score on a target state equals the source probe's score on that state translated into
        the source.
        """
        w = weight.float()
        mean_s, mean_t = self._on(self.mean[source], w), self._on(self.mean[target], w)
        w_t = self._on(self.read_maps[target], w) @ (self._on(self.write_maps[source], w) @ w)
        return w_t, bias + mean_s @ w - mean_t @ w_t

    def model_info(self, model):
        """What the frame file records about a model: its Hugging Face id, revision, block and start token, if any."""
        return dict(self.info.get("models", {}).get(model, {}))

    def to(self, device):
        """Move every map to a device. Returns self."""
        for d in (self.mean, self.read_maps, self.write_maps):
            for m in d:
                d[m] = d[m].to(device)
        return self

    @staticmethod
    def _on(t, like):
        return t if t.device == like.device else t.to(like.device)

    def save(self, path):
        torch.save(dict(format=FORMAT, version=1, mean=self.mean, read=self.read_maps, write=self.write_maps,
                        layers=self.layers, info=self.info), path)

    @classmethod
    def load(cls, path, layers=None):
        """Load a frame saved by Frame.save, or a frame file from the paper's runs (with its layers given)."""
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d.get("format") == FORMAT:
            return cls(d["mean"], d["read"], d["write"], d.get("layers"), d.get("info"))
        rule = d["rules"]["gsqrt"]
        return cls(d["mu"], rule["read"], rule["write"], layers, dict(units="gsqrt"))


def polar(m):
    """The nearest matrix with orthonormal rows (or columns, if it is tall)."""
    u, _, vt = torch.linalg.svd(m, full_matrices=False)
    return u @ vt


def units(std, gain=None, power=0.5, clamp=16.0):
    """Per-coordinate change of units t, so that coordinate i is multiplied by t[i].

    Without a gain, t = std ** -power. With the gain of the normalization through which the next block reads the
    stream, t = gain ** (1 - power) * std ** -power: the stream as the next block sees it, then partly standardized.
    Gains are clamped to [median / clamp, median * clamp]. The paper uses power 0.5 with gains.
    """
    std = std.clamp_min(1e-6)
    if gain is None:
        return std ** -power
    g = gain.float().abs().clamp_min(1e-3)
    g = g.clamp(g.median() / clamp, g.median() * clamp)
    return g ** (1 - power) * std ** -power


def generalized_procrustes(cross, models, width, reference=None, start=None, sweeps=30, tol=2e-3):
    """One matrix with orthonormal rows per model that best aligns the given cross-moments.

    cross[(a, b)] is a (d_a x d_b) cross-moment matrix for every ordered pair. Each sweep sets
    Q_m = polar(sum over other models o of cross[(m, o)] @ Q_o) for every model in turn.
    Without a start, the reference model gets the identity and the others one step against it.
    Stops after `sweeps` sweeps, or earlier once no Q changes by more than tol (relative). tol=None never stops early.
    Returns ({model: Q}, sweeps run, last change).
    """
    reference = reference or models[0]
    if start is None:
        other = next(m for m in models if m != reference)
        q = {reference: torch.eye(cross[reference, other].shape[0], width, dtype=torch.float64,
                                  device=cross[reference, other].device)}
        for m in models:
            if m != reference:
                q[m] = polar(cross[m, reference] @ q[reference])
    else:
        q = {m: start[m].double() for m in models}
    change = float("nan")
    for sweep in range(sweeps):
        change = 0.0
        for m in models:
            new = polar(sum(cross[m, o] @ q[o] for o in models if o != m))
            change = max(change, float((new - q[m]).norm() / new.norm()))
            q[m] = new
        if tol is not None and change < tol:
            break
    return q, sweep + 1, change


def _model_stats(docs, gain, power, device):
    """Mean, units and scale of one model from its documents (position 0 left out)."""
    x = torch.cat([h[1:] for h, _ in docs]).to(device).float()
    mean = x.mean(0)
    xc = x - mean
    t = units(xc.std(0), gain.to(device) if gain is not None else None, power)
    n = float((xc * t).norm(dim=1).mean())
    return mean, t, n


def _paired(docs_a, docs_b):
    """Concatenated (ia, ib) indices of paired positions over documents both models read."""
    ia, ib, base_a, base_b = [], [], 0, 0
    for (ha, oa), (hb, ob) in zip(docs_a, docs_b):
        a, b = pair_positions(oa, ob)
        ia.append(a + base_a)
        ib.append(b + base_b)
        base_a += len(ha)
        base_b += len(hb)
    return torch.from_numpy(np.concatenate(ia)), torch.from_numpy(np.concatenate(ib))


def _normalized_cross(xa, xb, device, chunk=32768):
    """xa.T @ xb / (|xa| |xb|), accumulated in float64 over chunks of rows."""
    g = torch.zeros(xa.shape[1], xb.shape[1], dtype=torch.float64, device=device)
    na = nb = 0.0
    for i in range(0, len(xa), chunk):
        a, b = xa[i:i + chunk].to(device).float(), xb[i:i + chunk].to(device).float()
        g += (a.T @ b).double()
        na += float((a ** 2).sum())
        nb += float((b ** 2).sum())
    return g / (na * nb) ** 0.5


def fit_frame(documents, gains=None, power=0.5, width=None, reference=None, sweeps=30, tol=2e-3, layers=None, device=None):
    """Fit a frame on states of several models reading the same documents.

    documents: {model: [(states, offsets), ...]}, one entry per document, in the same order for every model.
        states is (n_tokens, d) from one block of the model, offsets the (n_tokens, 2) character offsets.
    gains: {model: (d,)} normalization gains of the block after the one read (see models.read_gain), or None.
    Returns a Frame. Each model's mean, units and scale come from its own states. The rotations come from
    generalized Procrustes on the cross-moments of every pair of models at paired positions.
    """
    models = list(documents)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gains = gains or {}
    stats = {m: _model_stats(documents[m], gains.get(m), power, device) for m in models}
    width = width or max(s[0].shape[0] for s in stats.values())
    reference = reference or next(m for m in models if stats[m][0].shape[0] == width)

    # cross-moments of every pair in units, each model scaled to mean norm 1
    flat = {m: torch.cat([h for h, _ in documents[m]]) for m in models}
    cross = {}
    with torch.no_grad():
        for a, b in itertools.combinations(models, 2):
            ia, ib = _paired(documents[a], documents[b])
            (mu_a, t_a, n_a), (mu_b, t_b, n_b) = stats[a], stats[b]
            xa = (flat[a][ia].to(device).float() - mu_a) * t_a / n_a
            xb = (flat[b][ib].to(device).float() - mu_b) * t_b / n_b
            cross[a, b] = (xa.T @ xb).double() / len(xa)
            cross[b, a] = cross[a, b].T
        q, done, change = generalized_procrustes(cross, models, width, reference, sweeps=sweeps, tol=tol)

    read = {m: (stats[m][1][:, None] * q[m].float() / stats[m][2]).cpu() for m in models}
    write = {m: (stats[m][2] * q[m].float().T / stats[m][1][None, :]).cpu() for m in models}
    info = dict(units="gain" if gains else "std", power=power, sweeps=done, last_change=change)
    return Frame({m: s[0].cpu() for m, s in stats.items()}, read, write, layers, info)


def refine_joint(frame, documents, passages, weight=0.5, sweeps=12, device=None):
    """Rotate each model once more inside the frame so that token states and passage states agree together.

    documents: as for fit_frame (the token states the frame was fitted on).
    passages: {model: (n_windows, K)} passage states already in frame coordinates, the same windows in the same order
        for every model.
    The new rotations S come from generalized Procrustes on (1 - weight) * token cross-moments + weight * passage
    cross-moments, each pair normalized by the two models' norms. They start at the identity and run a fixed number of
    sweeps. The paper runs 12 sweeps at weight 0.5, which is not run to convergence.
    Returns a new Frame with read @ S and S.T @ write.
    """
    models = frame.models
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cross = {}
    with torch.no_grad():
        tokens = {m: frame.read(m, torch.cat([h for h, _ in documents[m]]).to(device)) for m in models}
        for a, b in itertools.combinations(models, 2):
            ia, ib = _paired(documents[a], documents[b])
            za, zb = tokens[a][ia.to(device)], tokens[b][ib.to(device)]
            tok = (za.T @ zb).double() / (za.norm() * zb.norm()).double()
            cross[a, b] = (1 - weight) * tok + weight * _normalized_cross(passages[a], passages[b], device)
            cross[b, a] = cross[a, b].T
        eye = {m: torch.eye(frame.width, dtype=torch.float64, device=device) for m in models}
        s, done, change = generalized_procrustes(cross, models, frame.width, start=eye, sweeps=sweeps, tol=None)
    s = {m: v.float().cpu() for m, v in s.items()}
    read = {m: frame.read_maps[m] @ s[m] for m in models}
    write = {m: s[m].T @ frame.write_maps[m] for m in models}
    info = dict(frame.info, joint_weight=weight, joint_sweeps=done, joint_last_change=change)
    return Frame(frame.mean, read, write, frame.layers, info)
