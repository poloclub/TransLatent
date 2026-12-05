"""Putting translated states into a model, and combining several sources."""
from contextlib import contextmanager

import torch

from .models import edit_block


@contextmanager
def stitch(model, layer, states, positions=None):
    """Run the model with its own states at one block replaced by given states.

    states: (seq, d) or (batch, seq, d) to replace the whole sequence, or (len(positions), d) with positions.
    positions: indices along the sequence to replace. Other positions keep the model's own states.

    Inside model.generate, only the first pass is changed: it reads the whole prompt. Later passes read one new token
    each and keep the model's own states.

        with stitch(model, layer=20, states=h):
            loss = model(ids, labels=ids).loss
    """
    def replace(h):
        # a one-token pass during generation comes after the prompt, so there is nothing to replace
        if h.shape[1] == 1 and (positions is not None or states.shape[-2] > 1):
            return h
        new = states.to(h.device, h.dtype)
        if positions is None:
            return new.expand_as(h) if new.dim() == h.dim() else new[None].expand_as(h)
        h = h.clone()
        h[:, positions] = new
        return h

    with edit_block(model, layer, replace):
        yield


def average_sources(frame, sources, target):
    """One state of the target model from several sources, each a dict {source model: states}.

    The translations are averaged around the target's mean, then rescaled so each position keeps the mean norm of
    the translations it averages (averaging shrinks the norm when sources disagree).
    """
    parts = torch.stack([frame.translate(s, target, h) - frame.mean[target].to(h.device) for s, h in sources.items()])
    avg = parts.mean(0)
    scale = parts.norm(dim=-1).mean(0) / avg.norm(dim=-1).clamp_min(1e-6)
    return frame.mean[target].to(avg.device) + avg * scale[..., None]
