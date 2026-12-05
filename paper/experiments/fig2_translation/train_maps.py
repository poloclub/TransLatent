"""The ceiling: a linear map from one model to another, trained on the receiver's next-token loss.

Both streams are put in standardized units (each coordinate centred and divided by its standard deviation on the fit
documents). The map starts from a ridge between the standardized streams. It is then trained by backpropagation
through the receiver's later blocks (both models frozen) on ccpair documents that no other fit uses. The kept map is
the checkpoint with the best recovery on the fit documents. Writes the trained file for the pair (paper/config/data.yaml).

Usage: python -m paper.experiments.fig2_translation.train_maps SOURCE TARGET
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

import translatent as tl
from paper.common import MODELS, Log, config, encode, load_docs, load_model, path


def standardized_ridge(za, zb, penalties):
    """Ridge from za to zb. The penalty is chosen on the last fifth of the rows, then the map is refitted on all."""
    n_val = len(za) // 5
    solve = lambda g, c, lam: torch.linalg.solve(
        g + lam * g.diagonal().mean() * torch.eye(len(g), device=g.device, dtype=g.dtype), c).float()
    g, c = (za[:-n_val].T @ za[:-n_val]).double(), (za[:-n_val].T @ zb[:-n_val]).double()
    errors = {lam: float(((za[-n_val:] @ solve(g, c, lam) - zb[-n_val:]) ** 2).mean()) for lam in penalties}
    lam = min(errors, key=errors.get)
    return solve((za.T @ za).double(), (za.T @ zb).double(), lam), lam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=list(MODELS))
    parser.add_argument("target", choices=list(MODELS))
    args = parser.parse_args()
    a, b = args.source, args.target
    cfg = config("fig2_translation")["trained"]
    log = Log()
    dev = "cuda"

    tok_a, model_a = load_model(a)
    tok_b, model_b = load_model(b)
    for p in list(model_a.parameters()) + list(model_b.parameters()):
        p.requires_grad_(False)
    layer_a, layer_b = MODELS[a]["block"], MODELS[b]["block"]
    states = {m: torch.load(path("states", model=m), weights_only=False) for m in (a, b)}

    # standardized units from the paired fit positions
    xa, xb = [], []
    for ra, rb in zip(states[a]["fit"], states[b]["fit"]):
        ia, ib = tl.pair_positions(ra["offs"], rb["offs"])
        xa.append(ra["H"][ia])
        xb.append(rb["H"][ib])
    xa, xb = torch.cat(xa).to(dev).float(), torch.cat(xb).to(dev).float()
    mean_a, mean_b = xa.mean(0), xb.mean(0)
    sd_a, sd_b = (xa - mean_a).std(0).clamp_min(1e-6), (xb - mean_b).std(0).clamp_min(1e-6)
    w0, lam = standardized_ridge((xa - mean_a) / sd_a, (xb - mean_b) / sd_b, cfg["penalties"])
    log(f"standardized ridge: penalty {lam} x mean diagonal")
    del xa, xb

    W = w0.clone().requires_grad_(True)
    c = torch.zeros(W.shape[1], device=dev, requires_grad=True)
    apply = lambda x, W, c: ((x - mean_a) / sd_a @ W + c) * sd_b + mean_b
    mean_state = torch.load(path("frame_joint"), weights_only=False)["mean"][b].to(dev)

    @torch.no_grad()
    def recovery(split, W, c):
        """Recovery of the current map on the cached documents of a split, against the receiver's mean state."""
        loss = {"native": [], "mean": [], "map": []}
        for ra, rb in zip(states[a][split], states[b][split]):
            ia, ib = tl.pair_positions(ra["offs"], rb["offs"])
            if len(ib) < 40:
                continue
            ids = torch.tensor([rb["ids"]], device=dev)
            target = ids[0, 1:]
            rows = torch.as_tensor(ib, device=dev)
            rows = rows[rows < ids.shape[1] - 1]
            score = lambda logits: float(F.cross_entropy(logits[0, :-1].float(), target, reduction="none")[rows].mean())
            loss["native"].append(score(model_b(ids).logits))
            everywhere = torch.arange(1, ids.shape[1], device=dev)
            with tl.stitch(model_b, layer_b, mean_state.expand(len(everywhere), -1), positions=everywhere):
                loss["mean"].append(score(model_b(ids).logits))
            with tl.stitch(model_b, layer_b, apply(ra["H"][ia].to(dev).float(), W, c), positions=torch.as_tensor(ib, device=dev)):
                loss["map"].append(score(model_b(ids).logits))
        m = {k: np.mean(v) for k, v in loss.items()}
        return (m["mean"] - m["map"]) / (m["mean"] - m["native"])

    best = (recovery("fit", W, c), W.detach().clone(), c.detach().clone(), 0)
    log(f"{a} -> {b}: ridge start, recovery on the fit documents {best[0]:.4f}")
    opt = torch.optim.Adam([W, c], lr=cfg["lr"])
    docs = load_docs("ccpair")[: cfg["train_documents"]]
    total = cfg["epochs"] * len(docs)
    seen, losses, history = 0, [], []
    rng = np.random.default_rng(0)
    with tl.capture(model_a, layer_a) as src:
        for _ in range(cfg["epochs"]):
            for i in rng.permutation(len(docs)):
                ids_a, off_a = encode(tok_a, a, docs[i], cfg["max_tokens"])
                ids_b, off_b = encode(tok_b, b, docs[i], cfg["max_tokens"])
                ia, ib = tl.pair_positions(off_a, off_b)
                if len(ib) < 20:
                    continue
                with torch.no_grad():
                    model_a(torch.tensor([ids_a], device=dev))
                with torch.enable_grad():
                    pred = apply(src["states"][0].float()[torch.as_tensor(ia, device=dev)], W, c)
                    with tl.stitch(model_b, layer_b, pred, positions=torch.as_tensor(ib, device=dev)):
                        logits = model_b(torch.tensor([ids_b], device=dev)).logits[0]
                    rows = torch.as_tensor(ib, device=dev)
                    rows = rows[rows < len(ids_b) - 1]
                    loss = F.cross_entropy(logits[rows].float(), torch.tensor(ids_b, device=dev)[rows + 1])
                    (loss / cfg["accumulate"]).backward()
                losses.append(float(loss))
                seen += 1
                if seen % cfg["accumulate"] == 0:
                    # warmup over 200 documents, then a cosine decay to a tenth
                    for group in opt.param_groups:
                        group["lr"] = cfg["lr"] * min(1.0, seen / 200) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * seen / total)))
                    torch.nn.utils.clip_grad_norm_([W, c], 1.0)
                    opt.step()
                    opt.zero_grad()
                if seen % cfg["eval_every"] == 0:
                    r = recovery("fit", W, c)
                    history.append(dict(docs=seen, train_loss=float(np.mean(losses)), fit_recovery=r))
                    log(f"{seen} documents: training loss {np.mean(losses):.3f}, recovery on the fit documents {r:.4f}")
                    losses = []
                    if r > best[0]:
                        best = (r, W.detach().clone(), c.detach().clone(), seen)

    torch.save(dict(W=best[1].half().cpu(), c=best[2].cpu(), mA=mean_a.cpu(), mB=mean_b.cpu(), sdA=sd_a.cpu(), sdB=sd_b.cpu(),
                    stopped=best[3], fit_recovery=best[0], history=history), path("trained", make=True, source=a, target=b))
    log(f"kept the map after {best[3]} documents, recovery on the fit documents {best[0]:.4f}")


if __name__ == "__main__":
    main()
