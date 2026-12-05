"""Stitching: replace a receiver's states at its frame block by states translated from each other model, and measure how
much of its next-token loss that recovers.

On each evaluation document, positions that pair with all five sources (never position 0) are replaced. Conditions, with
the keys used in the results files ({A} is the source):
  native             the receiver's own states (no replacement)
  mean               the receiver's mean state at every position but the first
  tokonly            the receiver's token table: its mean state for each token over the fit documents
  hub_gsqrt:{A}      TransLatent: the source's states through the frame
  tok_gsqrt:{A}      the receiver's token table plus the source's context part (state minus its token table) through the frame
  ridge:{A}          the ridge map on token states; ridgen:{A} the same rescaled to the receiver's mean norm
  trainedu:{A}       the map trained on the receiver's loss
  other_gsqrt        another document's states (from the first source) through the frame
  avg_gsqrt:{all}, tokavg_gsqrt:{all}   the mean over the five sources, rescaled to the mean of their norms
  {name}:{A}         with --frame or --maps, translations through another frame or per-pair maps; {name}n:{A} rescaled
Losses are averaged over the replaced positions of each document and kept per document.

Usage: python -m paper.experiments.fig2_translation.stitch RECEIVER [--out FILE]
           [--frame FILE --name unp] [--maps KEY --name vecmap] [--frame-key frame_joint]
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

import translatent as tl
from paper.common import FIT_ORDER, Log, MODELS, RESULTS, config, load_model, path, save_json

RULE = "gsqrt"   # the unit rule of the paper's frame, kept in the result keys


def token_table(rows):
    """A function from token ids to the model's mean state for each token over these documents (unseen tokens: the mean)."""
    ids = torch.cat([torch.tensor(r["ids"][1:]) for r in rows])
    h = torch.cat([r["H"][1:].float() for r in rows])
    mean = h.mean(0)
    uniq, inv = ids.unique(return_inverse=True)
    # each token's mean, shrunk towards the overall mean as if one more occurrence of the mean had been seen
    table = (torch.zeros(len(uniq), h.shape[1]).index_add_(0, inv, h) + mean) / (torch.bincount(inv).float()[:, None] + 1)
    index = {int(u): i for i, u in enumerate(uniq)}

    def lookup(token_ids, device):
        i = torch.tensor([index.get(int(t), -1) for t in token_ids])
        out = table[i.clamp_min(0)].clone()
        out[i < 0] = mean
        return out.to(device)
    return lookup


def rescale(x, centre, norm):
    """x moved so that its distance from centre is norm at every row."""
    d = x - centre
    return centre + d * (norm / d.norm(dim=1, keepdim=True).clamp_min(1e-6))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receiver", choices=list(MODELS))
    parser.add_argument("--out", help="output file (default: results/main/fig2/stitch/RECEIVER.json)")
    parser.add_argument("--frame-key", default="frame_joint", help="the frame TransLatent uses (a key of data.yaml paths)")
    parser.add_argument("--frame", help="another frame file whose translations are added as {name}:{A}")
    parser.add_argument("--maps", help="a data.yaml paths key of per-pair maps (W, mx, my) added as {name}:{A}")
    parser.add_argument("--name", help="key prefix for --frame or --maps")
    parser.add_argument("--documents", type=int, default=None)
    args = parser.parse_args()
    cfg = config("fig2_translation")["stitch"]
    n_docs = args.documents or cfg["eval_documents"]
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda"

    b = args.receiver
    sources = [a for a in FIT_ORDER if a != b]
    frame = tl.Frame.load(path(args.frame_key)).to(dev)
    extra_frame = tl.Frame.load(args.frame).to(dev) if args.frame else None
    mean_b = frame.mean[b]
    # the frame's map from each source to b, as one matrix (the means are handled separately)
    to_b = {a: frame.read_maps[a] @ frame.write_maps[b] for a in sources}

    sb = torch.load(path("states", model=b), weights_only=False)
    table_b, eval_b = token_table(sb["fit"]), sb["ev"]
    fit_b = torch.cat([r["H"][1:].float() for r in sb["fit"][: config("fig2_translation")["frame"]["fit_documents"]]])
    norm_b = float((fit_b - mean_b.cpu()).norm(dim=1).mean())
    del sb, fit_b

    src = {}
    for a in sources:
        sa = torch.load(path("states", model=a), weights_only=False)
        entry = dict(ev=sa["ev"], table=token_table(sa["fit"]))
        ridge = path("ridge", source=a, target=b)
        if ridge.exists():
            r = torch.load(ridge)
            entry["ridge"] = (r["W"].to(dev).float(), r["mx"].to(dev), r["my"].to(dev))
        trained = path("trained", source=a, target=b)
        if trained.exists():
            entry["trained"] = {k: v.to(dev).float() for k, v in torch.load(trained).items() if torch.is_tensor(v)}
        if args.maps:
            m = torch.load(path(args.maps, source=a, target=b))
            entry["extra"] = (m["W"].to(dev).float(), m["mx"].to(dev).float(), m["my"].to(dev).float())
        src[a] = entry
        del sa

    _, model = load_model(b)
    layer = MODELS[b]["block"]
    loss, cos = {}, {}
    done = 0
    for i in range(min(n_docs, len(eval_b))):
        rb = eval_b[i]
        # positions of the receiver that pair with every source
        match = {}
        ok = np.ones(len(rb["ids"]), dtype=bool)
        ok[0] = False
        for a in sources:
            ia, ib = tl.pair_positions(src[a]["ev"][i]["offs"], rb["offs"])
            full = np.full(len(rb["ids"]), -1)
            full[ib] = ia
            match[a] = full
            ok &= full >= 1
        if ok.sum() < cfg["min_paired"]:
            continue
        loss.setdefault("_paired_share", []).append(float(ok[1:].mean()))
        okt = torch.from_numpy(ok).to(dev)
        ids = rb["ids"]
        x = torch.tensor([ids], device=dev)
        target = x[0, 1:]
        rows = okt.nonzero()[:, 0]
        rows = rows[rows < len(ids) - 1]
        score = lambda logits: float(F.cross_entropy(logits[:-1].float(), target, reduction="none")[rows].mean())

        with tl.capture(model, layer) as seen:
            logits = model(x).logits[0]
        own = seen["states"][0].float()
        true = own[okt] - mean_b
        tb = table_b([ids[p] for p in okt.nonzero()[:, 0].tolist()], dev)
        conds = {"tokonly": tb}
        centred, context = [], []
        for a in sources:
            ra = src[a]["ev"][i]
            ia = torch.from_numpy(match[a][ok])
            ha = ra["H"][ia].to(dev).float()
            h = (ha - frame.mean[a]) @ to_b[a]
            ctx = (ha - src[a]["table"]([ra["ids"][p] for p in ia.tolist()], dev)) @ to_b[a]
            conds[f"hub_{RULE}:{a}"] = mean_b + h
            conds[f"tok_{RULE}:{a}"] = tb + ctx
            centred.append(h)
            context.append(ctx)
            if "ridge" in src[a]:
                W, mx, my = src[a]["ridge"]
                conds[f"ridge:{a}"] = my + (ha - mx) @ W
                conds[f"ridgen:{a}"] = rescale(conds[f"ridge:{a}"], mean_b, norm_b)
            if "trained" in src[a]:
                w = src[a]["trained"]
                conds[f"trainedu:{a}"] = ((ha - w["mA"]) / w["sdA"] @ w["W"] + w["c"]) * w["sdB"] + w["mB"]
            if extra_frame is not None:
                conds[f"{args.name}:{a}"] = extra_frame.translate(a, b, ha)
            if "extra" in src[a]:
                W, mx, my = src[a]["extra"]
                conds[f"{args.name}:{a}"] = my + (ha - mx) @ W
            if args.name and f"{args.name}:{a}" in conds:
                conds[f"{args.name}n:{a}"] = rescale(conds[f"{args.name}:{a}"], mean_b, norm_b)

        # another document's states, repeated to the length needed
        other = src[sources[0]]["ev"][(i + 1) % len(eval_b)]["H"][1:].to(dev).float()
        other = other[torch.arange(int(ok.sum()), device=dev) % len(other)]
        conds[f"other_{RULE}"] = mean_b + (other - frame.mean[sources[0]]) @ to_b[sources[0]]
        everyone = "+".join(sources)
        for name, parts, base in (("avg", centred, mean_b), ("tokavg", context, tb)):
            p = torch.stack(parts)
            m = p.mean(0)
            conds[f"{name}_{RULE}:{everyone}"] = base + m * (p.norm(dim=2).mean(0) / m.norm(dim=1).clamp_min(1e-6))[:, None]

        mean_states = mean_b.expand(len(own), -1).clone()
        mean_states[0] = own[0]
        with tl.stitch(model, layer, mean_states):
            result = {"native": score(logits), "mean": score(model(x).logits[0])}
        names = list(conds)
        for s in range(0, len(names), cfg["batch"]):
            chunk = names[s:s + cfg["batch"]]
            batch = own[None].repeat(len(chunk), 1, 1)
            for k, name in enumerate(chunk):
                batch[k, okt] = conds[name]
            with tl.stitch(model, layer, batch):
                out = model(x.expand(len(chunk), -1)).logits
            for k, name in enumerate(chunk):
                result[name] = score(out[k])
        for name, v in result.items():
            loss.setdefault(name, []).append(v)
        for name in names:
            cos.setdefault(name, []).append(float(F.cosine_similarity(conds[name] - mean_b, true, dim=1).mean()))
        done += 1
        if done % 10 == 1:
            m = {k: np.mean(v) for k, v in loss.items()}
            rec = lambda k: (m["mean"] - m[k]) / (m["mean"] - m["native"])
            log(f"document {done}: tokonly {rec('tokonly'):.3f}, TransLatent "
                f"{np.mean([rec(f'hub_{RULE}:{a}') for a in sources]):.3f}")

    out = args.out or RESULTS / "main/fig2/stitch" / f"{b}.json"
    save_json(dict(B=b, sources=sources, n_docs=done, per_doc_loss=loss, cos={k: float(np.mean(v)) for k, v in cos.items()}), out)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
