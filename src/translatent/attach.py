"""Add a model to a frame that is already fitted, without changing the other models."""
import torch

from .frame import Frame, _model_stats, _normalized_cross, _paired, polar


def attach(frame, name, documents, gain=None, power=0.5, passages=None, weight=0.5, layer=None, info=None, device=None):
    """Return a new frame with one more model, entered by a single rotation.

    documents: {model: [(states, offsets), ...]} for the new model and some or all of the frame's models, reading the
        same documents in the same order.
    gain: normalization gain of the block after the one read, as for fit_frame.
    The new model gets its own mean, units and scale, then the rotation that best matches the frame coordinates of the
    other models at paired positions. The frame's models are held fixed.

    passages: optional {model: (n_windows, d)} passage states (raw, not in the frame) for the same windows, for the new
        model and its partners. When given, each partner contributes (1 - weight) * token + weight * passage
        cross-moments, each normalized by the two norms, as in the paper's held-out-model test.
    info: optional dict about the new model, such as {"hf": "org/name", "revision": ..., "start_token": True}. It is
        kept in the frame and returned by model_info.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    partners = [m for m in documents if m != name and m in frame.models]
    mean, t, n = _model_stats(documents[name], gain, power, device)
    flat = {m: torch.cat([h for h, _ in documents[m]]) for m in [name] + partners}

    cross = 0
    with torch.no_grad():
        for o in partners:
            ia, ib = _paired(documents[name], documents[o])
            z = (flat[name][ia].to(device).float() - mean) * t / n
            u = frame.read(o, flat[o][ib].to(device))
            if passages is None:
                cross = cross + (z.T @ u).double() / len(z)
            else:
                tok = (z.T @ u).double() / (z.norm() * u.norm()).double()
                pz = (passages[name].to(device).float() - mean) * t / n
                pu = frame.read(o, passages[o].to(device))
                pas = _normalized_cross(pz - pz.mean(0), pu - pu.mean(0), device)
                cross = cross + (1 - weight) * tok + weight * pas
        q = polar(cross).float()

    read = dict(frame.read_maps, **{name: (t[:, None] * q / n).cpu()})
    write = dict(frame.write_maps, **{name: (n * q.T / t[None, :]).cpu()})
    means = dict(frame.mean, **{name: mean.cpu()})
    layers = dict(frame.layers, **({name: layer} if layer is not None else {}))
    meta = dict(frame.info)
    if info is not None:
        meta["models"] = dict(frame.info.get("models", {}), **{name: dict(info, attached=True)})
    return Frame(means, read, write, layers, meta)
