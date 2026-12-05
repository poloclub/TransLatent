"""Agreement by band between seeds of one architecture: models trained independently with everything else equal.

The frame here is one mean, scale and rotation per seed (generalized Procrustes against the mean of the others, on token
states of the fit documents). The token table is each seed's mean state per token. The context part is translated through
the rotations and split into the same five bands. Per ordered pair of seeds: cosine of the translated band with the
receiver's own band on held-out documents (every position; the tokenizer is shared).
Writes results/main/fig4/bands_seeds/FAMILY.json.

Usage: python -m paper.experiments.fig4_shared_private.seed_bands FAMILY [--out FILE]
"""
import argparse
import itertools

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from paper.common import RESULTS, Log, config, load_docs, save_json
from paper.timescale import BANDS, bands_of


def main():
    cfg = config("fig4_shared_private")["seeds"]
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=list(cfg["families"]))
    parser.add_argument("--out")
    args = parser.parse_args()
    arch, seeds = cfg["families"][args.family]
    names = [s.split("/")[-1] for s in seeds]
    log = Log()
    torch.set_grad_enabled(False)
    docs = load_docs("ccpair")
    first, stop = cfg["eval_range"]
    tok = AutoTokenizer.from_pretrained("gpt2" if arch == "gpt2" else seeds[0])
    ids_of = lambda t: tok(t, add_special_tokens=False, truncation=True, max_length=cfg["max_tokens"])["input_ids"]
    fit_ids = [i for i in map(ids_of, docs[: cfg["fit_documents"]]) if len(i) >= 16]
    eval_ids = [i for i in map(ids_of, docs[first:stop]) if len(i) >= 100]

    fit_h, eval_h = {}, {}
    for name, repo in zip(names, seeds):
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).to("cuda").eval()
        layers = model.transformer.h if arch == "gpt2" else model.gpt_neox.layers
        block, width = len(layers) // 2, model.config.hidden_size
        seen = {}
        layers[block - 1].register_forward_hook(lambda m, i, o: seen.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0]))

        def run(ids, model=model):
            model(torch.tensor([ids], device="cuda"))
            return seen["h"].float().cpu()
        fit_h[name], eval_h[name] = [run(i) for i in fit_ids], [run(i) for i in eval_ids]
        torch.cuda.empty_cache()
        log(f"{name}: states for {len(fit_ids)} fit and {len(eval_ids)} held-out documents")

    flat = torch.cat([torch.tensor(i[1:]) for i in fit_ids])
    uniq, inv = flat.unique(return_inverse=True)
    index = {int(u): k for k, u in enumerate(uniq)}
    mean, scale, table, z = {}, {}, {}, {}
    for m in names:
        h = torch.cat([x[1:] for x in fit_h[m]])
        mean[m] = h.mean(0)
        table[m] = (torch.zeros(len(uniq), width).index_add_(0, inv, h) + mean[m]) / (torch.bincount(inv, minlength=len(uniq)).float()[:, None] + 1)
        scale[m] = float((h - mean[m]).norm(dim=1).pow(2).mean().sqrt())
        z[m] = (h - mean[m]) / scale[m]
    rot = {m: torch.eye(width) for m in names}
    for _ in range(cfg["procrustes_rounds"]):
        ref = torch.stack([z[m] @ rot[m] for m in names]).mean(0)
        for m in names:
            u, _, vt = torch.linalg.svd(z[m].T @ ref)
            rot[m] = u @ vt

    def lookup(m, ids):
        i = torch.tensor([index.get(int(t), -1) for t in ids])
        out = table[m][i.clamp_min(0)].clone()
        out[i < 0] = mean[m]
        return out

    rows = []
    for a, b in itertools.permutations(names, 2):
        acc = {k: [] for k in BANDS + ["full", "state", "var:b1", "var:b5"] + [f"id:{band}" for band in BANDS]}
        move = lambda x: (x / scale[a]) @ rot[a] @ rot[b].T * scale[b]
        for d, ids in enumerate(eval_ids):
            ca, cb = eval_h[a][d][1:] - lookup(a, ids[1:]), eval_h[b][d][1:] - lookup(b, ids[1:])
            ba, bb = bands_of(ca), bands_of(cb)
            for band in BANDS:
                acc[band].append(float(F.cosine_similarity(move(ba[band]), bb[band], dim=1).mean()))
                acc[f"id:{band}"].append(float(F.cosine_similarity(ba[band], bb[band], dim=1).mean()))
            acc["full"].append(float(F.cosine_similarity(move(ca), cb, dim=1).mean()))
            acc["state"].append(float(F.cosine_similarity(move(eval_h[a][d][1:] - mean[a]), eval_h[b][d][1:] - mean[b], dim=1).mean()))
            acc["var:b1"].append(float((bb["b1"] ** 2).sum() / (cb ** 2).sum()))
            acc["var:b5"].append(float((bb["b5"] ** 2).sum() / (cb ** 2).sum()))
        rows.append(dict(a=a, b=b, **{k: float(np.mean(v)) for k, v in acc.items()}))
    mean_rows = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("a", "b")}
    log("translated band against the receiver's own: " + " ".join(f"{band} {mean_rows[band]:.3f}" for band in BANDS))
    out = args.out or RESULTS / "main/fig4/bands_seeds" / f"{args.family}.json"
    save_json(dict(family=args.family, block=block, width=width, seeds=seeds, n_fit=len(fit_ids), n_eval=len(eval_ids),
                   rows=rows, mean=mean_rows), out)


if __name__ == "__main__":
    main()
