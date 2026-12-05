"""The swap test for one receiver and its sources, and the 2 x 2 of what a map is fitted on and what it is tested on.

For each source A: the facts both A and the receiver B know, split by subject. Up to 5,000 fitting facts, and swaps
between facts of the same relation and split whose answers start with different tokens of B (at most 400 validation and
1,500 test swaps). Maps fitted on the fitting facts' keys, each centred on the key means:
  rot      orthogonal Procrustes and one scale ||Y||/||X||, the report's map
  ridge    ridge regression, its penalty chosen by R2 on the validation keys
  ridge_s  ridge rescaled by one factor so its validation predictions have B's spread
  ridge_c  ridge recoloured: along each principal direction of B's fitting keys, rescaled to B's validation variance
  white    a rotation between whitened keys
  rot_kc   rot, centred on the documents' means (document test only)
Controls at the chosen layers: self (B's own key for the donor fact), rand (a random rotation with the same scale), shuf
(a rotation fitted on shuffled facts), mean (B's mean key) and none (no swap).

--mode report, for the report's pairs: every pair of depths is searched, and every map is scored at the depths where the
rotation does best on validation swaps (the report's protocol) and at its own best depths. The 2 x 2 is run at the
rotation's depths and at half depth, with maps fitted on the 125 fitting documents (rot_doc, ridge_doc and recoloured
ridge_doc_c), each tested on the swap test and on the held-out documents (every paired position replaced).
--mode six, for our six models: the frame blocks only, or with --grid also matched depths for the maps fitted on keys.
The documents' maps are the released ones (the joint frame, ridge on tokens, ridge on tokens and passages, and
recoloured versions), plus rot_doc. The 2 x 2 is at the frame blocks, where the cached states are.
Writes pair_SOURCE__RECEIVER.json in the results folder.

Usage: python -m paper.experiments.appendix.fact_fitted_rotation.pairs RECEIVER SOURCE [SOURCE ...] --mode report|six [--grid]
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import translatent as tl
from paper.common import Log, path
from paper.experiments.appendix.fact_fitted_rotation.protocol import (CFG, MODELS, OUT, REPORTED, depth_layers, encode_key, facts,
                                                                      load, make_swaps, mcnemar, pad, pad_id, split_of, swapped)

DEV = "cuda"
METHODS = ["rot", "ridge", "ridge_s", "ridge_c", "white"]


def polar(m):
    u, _, vt = torch.linalg.svd(m, full_matrices=False)
    return u @ vt


def wilson(k, n):
    """95% Wilson interval of a success rate."""
    if n == 0:
        return [0.0, 0.0]
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def inv_sqrt(c, eps):
    """C^(-1/2) and C^(1/2) of a covariance regularized by eps."""
    ev, v = torch.linalg.eigh(c + eps * torch.eye(len(c), device=c.device, dtype=c.dtype))
    return (v * ev.clamp_min(1e-12).rsqrt()) @ v.T, (v * ev.clamp_min(0).sqrt()) @ v.T


def fit_key_maps(xa, yb, xa_val, yb_val, cache_a, cache_b):
    """Every map fitted on fact keys. The caches hold what depends on one side only (whitening, B's directions)."""
    mx, my = xa.mean(0), yb.mean(0)
    xc, yc = xa - mx, yb - my
    s = float(yc.norm() / xc.norm())
    r = polar((xc.T @ yc).double()).float()
    maps = {"rot": lambda z, r=r: my + s * (z - mx) @ r}
    c, cxy = (xc.T @ xc).double(), (xc.T @ yc).double()
    tr = float(c.trace()) / len(c)
    eye = torch.eye(len(c), device=DEV, dtype=c.dtype)
    best = None
    for lam in CFG["ridge_penalties"]:
        w = torch.linalg.solve(c + lam * tr * eye, cxy).float()
        pred = my + (xa_val - mx) @ w
        r2 = float(1 - ((pred - yb_val) ** 2).sum() / ((yb_val - yb_val.mean(0)) ** 2).sum())
        if best is None or r2 > best[0]:
            best = (r2, lam, w)
    r2, lam, w = best
    maps["ridge"] = lambda z: my + (z - mx) @ w
    pv, yvc = (xa_val - mx) @ w, yb_val - my
    spread = float(yvc.norm() / pv.norm())
    maps["ridge_s"] = lambda z: my + spread * ((z - mx) @ w)
    if "U" not in cache_b:
        ev, u = torch.linalg.eigh((yc.T @ yc).double())
        cache_b["U"] = u[:, ev > ev.max() * 1e-9].float()
    u = cache_b["U"]
    sc = ((yvc @ u).var(0) / (pv @ u).var(0).clamp_min(1e-12)).sqrt().clamp(max=CFG["recolour_max"])

    def recoloured(z):
        p = (z - mx) @ w
        q = p @ u
        return my + p - q @ u.T + (q * sc) @ u.T

    maps["ridge_c"] = recoloured
    reg = CFG["whitening"]
    if "white" not in cache_a:
        ca = (xc.T @ xc).double() / len(xc)
        cache_a["white"] = inv_sqrt(ca, reg * float(ca.trace()) / len(ca))
    if "white" not in cache_b:
        cb = (yc.T @ yc).double() / len(yc)
        cache_b["white"] = inv_sqrt(cb, reg * float(cb.trace()) / len(cb))
    (a_inv, _), (b_inv, b_half) = cache_a["white"], cache_b["white"]
    rw = polar(a_inv @ xc.T.double() @ yc.double() @ b_inv)
    mw = (a_inv @ rw @ b_half).float()
    maps["white"] = lambda z: my + (z - mx) @ mw
    info = dict(ridge_lam=lam, ridge_val_r2=r2, ridge_rescale=spread, rot_scale=s, recol_factor_median=float(sc.median()),
                recol_factor_max=float(sc.max()))
    return maps, info, (mx, my, s, r, xc, yc)


def diagnostics(new, true):
    """How a map's keys compare with B's own: mean cosine, and norm ratio, around B's mean."""
    mt = true.mean(0)
    a, b = new - mt, true - mt
    return dict(cos=float(F.cosine_similarity(a, b, dim=1).mean()), norm_ratio=float(a.norm(dim=1).mean() / b.norm(dim=1).mean()))


def recolour(w, mx, my, x, y):
    """An affine map whose predictions are rescaled, along each principal direction of y, to y's variance."""
    yc = y - y.mean(0)
    ev, u = torch.linalg.eigh((yc.T @ yc).double())
    u = u[:, ev > ev.max() * 1e-9].float()
    p = my + (x - mx) @ w - y.mean(0)
    sc = ((yc @ u).var(0) / (p @ u).var(0).clamp_min(1e-12)).sqrt().clamp(max=CFG["recolour_max"])

    def f(z):
        p = my + (z - mx) @ w - y.mean(0)
        q = p @ u
        return y.mean(0) + p - q @ u.T + (q * sc) @ u.T

    return f, float(sc.median())


def fit_document_maps(xa, yb, doc):
    """Maps fitted on paired token positions of the fitting documents."""
    mx, my = xa.mean(0), yb.mean(0)
    xc, yc = xa - mx, yb - my
    s = float(yc.norm() / xc.norm())
    r = polar((xc.T @ yc).double()).float()
    maps = {"rot_doc": lambda z: my + s * (z - mx) @ r}
    # the frame's recipe without the gains or passages: each coordinate divided by the square root of its standard
    # deviation, both sides scaled to unit mean norm, one rotation, mapped back
    ua, ub = xa.std(0).clamp_min(1e-6) ** -0.5, yb.std(0).clamp_min(1e-6) ** -0.5
    a_, b_ = xc * ua, yc * ub
    na, nb = float(a_.norm(dim=1).mean()), float(b_.norm(dim=1).mean())
    ru = polar(((a_ / na).T @ (b_ / nb)).double()).float()
    maps["rot_doc_u"] = lambda z: my + (((z - mx) * ua / na) @ ru) * nb / ub
    del a_, b_
    val = torch.from_numpy(doc % 4 == 2).to(DEV)
    xt, yt = xa[~val], yb[~val]
    mxt, myt = xt.mean(0), yt.mean(0)
    c, cxy = ((xt - mxt).T @ (xt - mxt)).double(), ((xt - mxt).T @ (yt - myt)).double()
    tr = float(c.trace()) / len(c)
    eye = torch.eye(len(c), device=DEV, dtype=c.dtype)
    scores = []
    for lam in CFG["document_ridge_penalties"]:
        w = torch.linalg.solve(c + lam * tr * eye, cxy).float()
        pred = myt + (xa[val] - mxt) @ w
        scores.append((float(1 - ((pred - yb[val]) ** 2).sum() / ((yb[val] - yb[val].mean(0)) ** 2).sum()), lam))
    r2, lam = max(scores)
    c = (xc.T @ xc).double()
    w = torch.linalg.solve(c + lam * float(c.trace()) / len(c) * eye, (xc.T @ yc).double()).float()
    maps["ridge_doc"] = lambda z: my + (z - mx) @ w
    maps["ridge_doc_c"], median = recolour(w, mx, my, xa, yb)
    return maps, dict(ridge_doc_lam=lam, ridge_doc_val_r2=r2, ridge_doc_recol_median=median, rot_doc_scale=s, n_positions=len(xa))


class Receiver:
    """The receiving model, its keys and the swap test."""

    def __init__(self, name, fs):
        self.name = name
        self.tok, self.model, start = load(name)
        self.pad = pad_id(self.tok)
        self.enc = [encode_key(self.tok, start, f["template"], f["subject"]) for f in fs]
        self.k = torch.load(path("fact_keys", model=name))
        assert self.k["fids"] == list(range(len(fs))), "keys file built on another fact list"
        self.answers, self.known, self.n_layers = self.k["ans_tok"], self.k["recall"], self.k["n_layers"]

    def keys(self, layer):
        return self.k["keys"][:, layer].to(DEV).float()

    def swaps(self, layer, donors, recipients, new):
        """Swap success (B now gives the donor's answer) and B keeping its own answer, per swap."""
        success, kept = [], []
        for i in range(0, len(donors), 500):
            a, b = donors[i:i + 500], recipients[i:i + 500]
            ids = [self.enc[j][0] for j in b]
            x, mask = pad(ids, self.pad, DEV)
            last = torch.tensor([len(t) - 1 for t in ids], device=DEV)
            if new is None:
                logits = self.model(input_ids=x, attention_mask=mask).logits
            else:
                with swapped(self.model, layer, torch.tensor([self.enc[j][1] for j in b], device=DEV), new[i:i + 500]):
                    logits = self.model(input_ids=x, attention_mask=mask).logits
            top1 = logits[torch.arange(len(ids), device=DEV), last].argmax(-1).cpu()
            success.append(top1 == self.answers[a])
            kept.append(top1 == self.answers[b])
        return torch.cat(success), torch.cat(kept)

    def documents(self, rows_a, rows_b, layer, maps, mean_b):
        """Recovery on held-out documents when every paired position of B is replaced by each map's translation."""
        losses = defaultdict(list)
        for a, b in zip(rows_a, rows_b):
            ia, ib = tl.pair_positions(a["offs"], b["offs"])
            if len(ia) < 40:
                continue
            ids = b["ids"]
            x = torch.tensor([ids], device=DEV)
            pos = torch.from_numpy(ib).to(DEV)
            scored = pos[pos < len(ids) - 1]
            target = torch.tensor(ids, device=DEV)[scored + 1]
            ha = a["H"][torch.from_numpy(ia)].to(DEV).float()
            conditions = {"native": None, "mean": mean_b.expand(len(pos), -1)} | {k: f(ha) for k, f in maps.items()}
            for k, new in conditions.items():
                if new is None:
                    logits = self.model(x).logits[0]
                else:
                    with swapped(self.model, layer, pos, new, rows=torch.zeros_like(pos)):
                        logits = self.model(x).logits[0]
                losses[k].append(float(F.cross_entropy(logits[scored].float(), target)))
        lm, ln = np.mean(losses["mean"]), np.mean(losses["native"])
        recovery = {k: float((lm - np.mean(v)) / (lm - ln)) for k, v in losses.items() if k not in ("native", "mean")}
        return recovery, dict(native=float(ln), mean=float(lm), docs=len(losses["native"]))


def document_rows(name, split, layer, mode, cache):
    """A model's states on the fitting or held-out documents at one block."""
    if mode == "six":
        s = cache.setdefault(name, torch.load(path("states", model=name), weights_only=False))
        assert s["layer"] == layer
        return [dict(d=r["d"], ids=r["ids"], offs=r["offs"], H=r["H"]) for r in s[split][:CFG["documents"]]]
    s = cache.setdefault(name, torch.load(path("fact_documents", model=name), weights_only=False))
    return [dict(d=r["d"], ids=r["ids"], offs=r["offs"], H=r["H"][layer]) for r in s[split]]


def paired_states(rows_a, rows_b):
    """A's and B's states at every paired position of the documents, and each position's document."""
    xa, yb, doc = [], [], []
    for a, b in zip(rows_a, rows_b):
        assert a["d"] == b["d"]
        ia, ib = tl.pair_positions(a["offs"], b["offs"])
        if len(ia) < 5:
            continue
        xa.append(a["H"][torch.from_numpy(ia)])
        yb.append(b["H"][torch.from_numpy(ib)])
        doc += [a["d"]] * len(ia)
    return torch.cat(xa).to(DEV).float(), torch.cat(yb).to(DEV).float(), np.array(doc)


def released_maps(a, b, xa, yb, frame):
    """The released maps from A to B at the frame blocks: the joint frame and both ridge maps, plain and recoloured."""
    maps = {"hub": lambda z, ma=frame.mean[a].to(DEV), mb=frame.mean[b].to(DEV),
            t=(frame.read_maps[a].to(DEV) @ frame.write_maps[b].to(DEV)): mb + (z - ma) @ t}
    info = {}
    for key, name in (("ridge", "ridge"), ("ridgej", "ridge_passages")):
        m = torch.load(path(name, source=a, target=b), weights_only=False)
        w, mx, my = (m[k].to(DEV).float() for k in ("W", "mx", "my"))
        maps[key] = lambda z, w=w, mx=mx, my=my: my + (z - mx) @ w
        maps[key + "_c"], info[key + "_recol_median"] = recolour(w, mx, my, xa, yb)
    return maps, info


def run_pair(rec, a, fs, mode, grid, out_dir, log, cache):
    b = rec.name
    split = np.array([split_of(f["subject"]) for f in fs])
    relations = np.array([f["rel"] for f in fs])
    ka = torch.load(path("fact_keys", model=a))
    assert ka["fids"] == rec.k["fids"]
    both = (ka["recall"] & rec.known).numpy()
    index = {s: np.nonzero(both & (split == s))[0] for s in ("train", "val", "test")}
    train = np.sort(np.random.default_rng(0).permutation(index["train"])[:CFG["fit_facts"]])
    v1, v2 = make_swaps(index["val"], rec.answers, relations, CFG["val_swaps"], 1)
    t1, t2 = make_swaps(index["test"], rec.answers, relations, CFG["test_swaps"], 2)
    res = dict(A=a, B=b, mode=mode, n_facts=len(fs), recall_A=float(ka["recall"].float().mean()), recall_B=float(rec.known.float().mean()),
               both=int(both.sum()), n_train=len(train), n_val_keys=len(index["val"]), n_val_swaps=len(v1), n_test_swaps=len(t1))
    log(f"{a} -> {b}: {both.sum()} facts known to both; {len(train)} fitting, {len(v1)} validation and {len(t1)} test swaps")
    n_a, n_b = ka["n_layers"], rec.n_layers
    block = {m: MODELS[m]["block"] for m in (a, b)}
    if mode == "report":
        layers_b = sorted(set(depth_layers(n_b, CFG["depths"])))
        pairs = [(la, lb) for lb in layers_b for la in sorted(set(depth_layers(n_a, CFG["depths"])))]
    elif grid:
        pairs = sorted(set(zip(depth_layers(n_a, CFG["depths"]), depth_layers(n_b, CFG["depths"]))) | {(block[a], block[b])},
                       key=lambda p: p[1])
        layers_b = sorted(set(lb for _, lb in pairs))
    else:
        pairs, layers_b = [(block[a], block[b])], [block[b]]
    v1_, t1_ = torch.from_numpy(v1).to(DEV), torch.from_numpy(t1).to(DEV)

    # validation swaps at every pair of layers searched
    val, self_val = {}, {}
    for lb in layers_b:
        yb = rec.keys(lb)
        self_val[lb] = float(rec.swaps(lb, v1, v2, yb[v1_])[0].float().mean())
        cache_a, cache_b = {}, {}
        for la in [la for la, l in pairs if l == lb]:
            xa = ka["keys"][:, la].to(DEV).float()
            maps, info, _ = fit_key_maps(xa[train], yb[train], xa[index["val"]], yb[index["val"]], cache_a.setdefault(la, {}), cache_b)
            val[la, lb] = {k: float(rec.swaps(lb, v1, v2, maps[k](xa[v1_]))[0].float().mean()) for k in METHODS} | {"info": info}
            del xa
        log(f"{a} -> {b}: block {lb}: self {self_val[lb]:.3f}, best rotation {max(val[p]['rot'] for p in pairs if p[1] == lb):.3f}")
    # each map's best layers on validation swaps; ties go to the pair closest in relative depth
    best = {k: max(val, key=lambda p: (val[p][k], -abs(p[0] / n_a - p[1] / n_b))) for k in METHODS}
    res["val_grid"] = {f"{la},{lb}": v for (la, lb), v in val.items()}
    res["self_val"] = {str(k): v for k, v in self_val.items()}
    res["best_layers"] = {k: list(map(int, v)) for k, v in best.items()}

    def test_at(la, lb):
        xa, yb = ka["keys"][:, la].to(DEV).float(), rec.keys(lb)
        maps, info, (mx, my, s, r, xc, yc) = fit_key_maps(xa[train], yb[train], xa[index["val"]], yb[index["val"]], {}, {})
        q = polar(torch.randn(xc.shape[1], yc.shape[1], generator=torch.Generator().manual_seed(0)).to(DEV).double()).float()
        shuffled = polar((xc.T @ yc[torch.from_numpy(np.random.default_rng(3).permutation(len(xc))).to(DEV)]).double()).float()
        xd, true = xa[t1_], yb[t1_]
        conds = {k: maps[k](xd) for k in METHODS} | {"self": true, "rand": my + s * (xd - mx) @ q, "shuf": my + s * (xd - mx) @ shuffled,
                                                    "mean": my.expand(len(t1), -1)}
        out = {}
        for k, new in list(conds.items()) + [("none", None)]:
            success, kept = rec.swaps(lb, t1, t2, new)
            out[k] = dict(acc=float(success.float().mean()), ci95=wilson(int(success.sum()), len(success)), kept_own=float(kept.float().mean()),
                          succ=success.numpy().astype(int).tolist())
            if new is not None and k != "mean":
                out[k].update(diagnostics(new, true))
        for k in out:
            if k != "rot":
                out[k]["mcnemar_p_vs_rot"] = mcnemar(np.array(out[k]["succ"], bool), np.array(out["rot"]["succ"], bool))
        out["_info"] = info
        return out

    la0, lb0 = best["rot"]
    test = {"rot_layers": test_at(la0, lb0)}
    log(f"{a} -> {b}: test at the rotation's layers ({la0}, {lb0}): "
        + " ".join(f"{k} {v['acc']:.3f}" for k, v in test["rot_layers"].items() if not k.startswith("_")))
    if mode == "report" or grid:
        own = {}
        for k in METHODS:
            at = test["rot_layers"] if tuple(best[k]) == (la0, lb0) else test_at(*best[k])
            own[k] = dict(layers=list(map(int, best[k])), acc=at[k]["acc"], ci95=at[k]["ci95"], self=at["self"]["acc"])
        test["own_layers"] = own
    res["test"] = test
    if (a, b) in REPORTED:
        res["reported"] = dict(self=REPORTED[a, b][0], rot=REPORTED[a, b][1])

    # what a map is fitted on (fact keys or documents) against what it is tested on (swaps or documents)
    res["two_by_two"] = {}
    if mode == "report":
        layer_pairs = [(la0, lb0)] + ([(n_a // 2, n_b // 2)] if (n_a // 2, n_b // 2) != (la0, lb0) else [])
    else:
        layer_pairs = [(block[a], block[b])]
    for la, lb in layer_pairs:
        xa_doc, yb_doc, doc = paired_states(document_rows(a, "fit", la, mode, cache), document_rows(b, "fit", lb, mode, cache))
        held_a, held_b = document_rows(a, "ev", la, mode, cache), document_rows(b, "ev", lb, mode, cache)
        xa, yb = ka["keys"][:, la].to(DEV).float(), rec.keys(lb)
        kmaps, kinfo, (mx, my, s, r, _, _) = fit_key_maps(xa[train], yb[train], xa[index["val"]], yb[index["val"]], {}, {})
        kmaps["rot_kc"] = lambda z, r=r, s=s, mxd=xa_doc.mean(0), myd=yb_doc.mean(0): myd + s * (z - mxd) @ r
        if mode == "report":
            dmaps, dinfo = fit_document_maps(xa_doc, yb_doc, doc)
        else:
            dmaps, dinfo = released_maps(a, b, xa_doc, yb_doc, cache.setdefault("_frame", tl.Frame.load(path("frame_joint"))))
            fitted, finfo = fit_document_maps(xa_doc, yb_doc, doc)
            dmaps.update(rot_doc=fitted["rot_doc"], rot_doc_u=fitted["rot_doc_u"])
            dinfo.update(finfo)
        xd, true = xa[t1_], yb[t1_]
        swap = {}
        tested = [("key:" + k, f) for k, f in kmaps.items() if k != "rot_kc"] + [("doc:" + k, f) for k, f in dmaps.items()] + [("self", None)]
        for k, f in tested:
            new = true if f is None else f(xd)
            success, kept = rec.swaps(lb, t1, t2, new)
            swap[k] = dict(acc=float(success.float().mean()), ci95=wilson(int(success.sum()), len(success)), kept_own=float(kept.float().mean()),
                           **diagnostics(new, true))
        every = {"key:" + k: f for k, f in kmaps.items()} | {"doc:" + k: f for k, f in dmaps.items()}
        recovery, base = rec.documents(held_a, held_b, lb, every, yb_doc.mean(0))
        res["two_by_two"][f"{la},{lb}"] = dict(layers=[la, lb], depth=[la / n_a, lb / n_b], swap=swap, doc_recovery=recovery, doc_base=base,
                                               key_info=kinfo, doc_info=dinfo)
        log(f"{a} -> {b}: at ({la}, {lb}): swap " + " ".join(f"{k} {v['acc']:.3f}" for k, v in swap.items())
            + " | documents " + " ".join(f"{k} {v:.3f}" for k, v in recovery.items()))
        del xa_doc, yb_doc, xa
    out = Path(out_dir) / f"pair_{a}__{b}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"))
    log(f"{a} -> {b}: wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receiver", choices=list(MODELS))
    parser.add_argument("sources", nargs="+", choices=list(MODELS))
    parser.add_argument("--mode", choices=["report", "six"], required=True)
    parser.add_argument("--grid", action="store_true", help="six mode: also search matched depths for the maps fitted on keys")
    parser.add_argument("--out-dir", default=OUT)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    log = Log()
    fs = facts()
    rec = Receiver(args.receiver, fs)
    cache = {}
    for a in args.sources:
        run_pair(rec, a, fs, args.mode, args.grid, args.out_dir, log, cache)


if __name__ == "__main__":
    main()
