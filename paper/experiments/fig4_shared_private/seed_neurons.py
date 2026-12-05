"""The seed baseline for Fig. 4b: do two trainings of one architecture compute a shared feature with the same neurons?

The pipeline of neurons.py, rebuilt at a small scale for models that differ only in their random seed:
  states    the first documents of the ccpair split; the state after the middle block and the activation of every MLP
            neuron up to it, averaged over 200-character windows (stride 100, at least 8 tokens)
  frame     one mean, scale and rotation per seed (generalized Procrustes on the window states)
  features  one TopK dictionary on the pooled frame coordinates of all seeds; a feature is shared when its activations
            correlate at 0.7 or more between every pair of seeds; traced: shared features firing on 1% to 10% of windows
  neurons   each neuron's exact contribution to a feature's pre-activation; per seed and feature, the 300 neurons whose
            contribution differs most between windows where the feature fires and where it does not
Modes:
  featcorr  per seed pair, the median over traced features of the feature's activation correlation
            (results/main/fig4/neurons_seeds/featcorr_FAMILY.json)
  allmatch  the top 100 neurons of one seed matched against every neuron of another, signed and sign-aware, with the chance
            level of the best match (results/main/fig4/neurons_seeds/allmatch_FAMILY.json)

Usage: python -m paper.experiments.fig4_shared_private.seed_neurons {featcorr,allmatch} FAMILY [--out-dir DIR]
"""
import argparse
import itertools

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import translatent as tl
from paper.common import RESULTS, Log, config, load_docs, save_json
from paper.mlp import mlp_writes

dev = "cuda"


def main():
    cfg = config("fig4_shared_private")
    families, scfg = cfg["seeds"]["families"], cfg["seed_neurons"]
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["featcorr", "allmatch"])
    parser.add_argument("family", choices=list(families))
    parser.add_argument("--out-dir", default=RESULTS / "main/fig4/neurons_seeds")
    args = parser.parse_args()
    arch, seeds = families[args.family]
    names = [s.split("/")[-1] for s in seeds]
    log = Log()
    docs = load_docs("ccpair")[: scfg["documents"]]
    tok = AutoTokenizer.from_pretrained("gpt2" if arch == "gpt2" else seeds[0])
    enc = [tok(t, add_special_tokens=False, truncation=True, max_length=511, return_offsets_mapping=True) for t in docs]
    n_win, stride = scfg["windows"], scfg["stride"]

    # window means of the middle state and of every neuron up to it
    x, acts, writes, keep_all = {}, {}, {}, None
    with torch.no_grad():
        for name, repo in zip(names, seeds):
            model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).to(dev).eval()
            layers = tl.blocks(model)
            mid, width = len(layers) // 2, model.config.hidden_size
            cap = {}
            hooks = [layers[mid - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0]))]
            for l in range(mid):
                hooks.append(layers[l].mlp.act.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(l, o[0])))
            writes[name] = torch.cat([mlp_writes(layers[l]) for l in range(mid)]).cpu()
            n_neurons = writes[name].shape[0]
            xs = torch.zeros(len(docs), n_win, width)
            ac = torch.zeros(len(docs), n_win, n_neurons, dtype=torch.float16)
            counts = torch.zeros(len(docs), n_win)
            for di, e in enumerate(enc):
                ids = e["input_ids"]
                if len(ids) < 16:
                    continue
                model(torch.tensor([ids], device=dev))
                w = torch.tensor([o[0] for o in e["offset_mapping"]], device=dev) // stride
                a = torch.cat([cap[l] for l in range(mid)], 1)
                tot_h, tot_a, c = torch.zeros(n_win, width, device=dev), torch.zeros(n_win, n_neurons, device=dev), torch.zeros(n_win, device=dev)
                for shift in (0, 1):
                    ok = ((w - shift) >= 0) & ((w - shift) < n_win)
                    tot_h.index_add_(0, (w - shift)[ok], cap["h"][ok])
                    tot_a.index_add_(0, (w - shift)[ok], a[ok])
                    c.index_add_(0, (w - shift)[ok], torch.ones(int(ok.sum()), device=dev))
                xs[di], ac[di], counts[di] = (tot_h / c.clamp_min(1)[:, None]).cpu(), (tot_a / c.clamp_min(1)[:, None]).half().cpu(), c.cpu()
            keep = counts >= scfg["min_tokens"]
            x[name], acts[name], keep_all = xs[keep], ac[keep], keep
            for h in hooks:
                h.remove()
            del model
            torch.cuda.empty_cache()
            log(f"{name}: {int(keep.sum())} windows, {n_neurons} neurons")
    wdoc = keep_all.nonzero()[:, 0]
    train = wdoc % 20 != 0

    # the frame: one mean, scale and rotation per seed
    mean = {m: x[m][train].mean(0) for m in names}
    scale = {m: float((x[m][train] - mean[m]).norm(dim=1).pow(2).mean().sqrt()) for m in names}
    z = {m: ((x[m] - mean[m]) / scale[m]).to(dev) for m in names}
    rot = {m: torch.eye(width, device=dev) for m in names}
    train_d = train.to(dev)
    for _ in range(4):
        ref = torch.stack([z[m][train_d] @ rot[m] for m in names]).mean(0)
        for m in names:
            u, _, vt = torch.linalg.svd(z[m][train_d].T @ ref)
            rot[m] = u @ vt
    u = {m: z[m] @ rot[m] for m in names}

    # one dictionary on the pooled frame coordinates
    d = tl.train_topk(torch.cat([u[m][train_d] for m in names]), scfg["size"], k=16, epochs=scfg["epochs"], batch=scfg["batch"],
                      silent_steps=500, min_silent=32, revive_k=128)
    with torch.no_grad():
        act = {m: d.encode(u[m]) for m in names}
        freq = torch.stack([(act[m] > 0).float().mean(0) for m in names]).mean(0)
        weakest = torch.stack([tl.dictionary.correlation(act[a], act[b]) for a, b in itertools.combinations(names, 2)]).min(0).values
        core = (freq > 1e-4) & (weakest >= 0.7)
        feats = (core & (freq >= 0.01) & (freq <= 0.10)).nonzero()[:, 0].tolist()
    log(f"{int(core.sum())} shared features, {len(feats)} traced")
    out_dir = args.out_dir

    if args.mode == "featcorr":
        pc = torch.stack([tl.dictionary.correlation(act[a], act[b]) for a, b in itertools.combinations(names, 2)])[:, torch.tensor(feats)]
        save_json(dict(family=args.family, n_feats=len(feats), pair_medians=[float(v) for v in pc.median(1).values],
                       median_over_pairs=float(pc.median(1).values.median()), weakest_pair_median=float(weakest[torch.tensor(feats)].median())),
                  f"{out_dir}/featcorr_{args.family}.json")
        return

    # per seed and feature: the 300 neurons whose contribution differs most where it fires
    top_act, top_write = {}, {}
    with torch.no_grad():
        for m in names:
            a = acts[m].to(dev).float()
            wh = (writes[m].to(dev) @ rot[m]) / scale[m]                   # each neuron's write direction in the frame
            for f in feats:
                on = act[m][:, f] > 0
                diff = (a[on].mean(0) - a[~on].mean(0)) * (wh @ d.We[f])
                j = diff.topk(scfg["top_neurons"]).indices
                aj = a[:, j] - a[:, j].mean(0)
                top_act[m, f] = aj / aj.norm(dim=0).clamp_min(1e-9)
                top_write[m, f] = wh[j] / wh[j].norm(dim=1, keepdim=True)
            del a
        z_all, w_all = {}, {}
        for m in names:
            a = acts[m].to(dev).float()
            a = a - a.mean(0)
            z_all[m] = (a / a.norm(dim=0).clamp_min(1e-9)).half()
            wh = (writes[m].to(dev) @ rot[m]) / scale[m]
            w_all[m] = wh / wh.norm(dim=1, keepdim=True).clamp_min(1e-9)
        rows = []
        for a, b in itertools.permutations(names, 2):
            xa = torch.cat([top_act[a, f][:, :100].T for f in feats]).half()
            ha = torch.cat([top_write[a, f][:100] for f in feats])
            rolled = z_all[b].roll(z_all[b].shape[0] // 2, 0)               # chance level: other windows
            o = {k: [] for k in ("fire", "write", "fire_abs", "write_signed", "neg", "fire_null", "fire_abs_null")}
            for s in range(0, len(xa), 4096):
                c = (xa[s:s + 4096] @ z_all[b]).float()
                v, j = c.max(1)
                va, ja = c.abs().max(1)
                sign = torch.sign(c.gather(1, ja[:, None])[:, 0])
                h = ha[s:s + 4096]
                cn = (xa[s:s + 4096] @ rolled).float()
                for k, t in (("fire", v), ("write", (h * w_all[b][j]).sum(1)), ("fire_abs", va), ("write_signed", (h * w_all[b][ja]).sum(1) * sign),
                             ("neg", (sign < 0).float()), ("fire_null", cn.max(1).values), ("fire_abs_null", cn.abs().max(1).values)):
                    o[k].append(t)
            o = {k: torch.cat(v).reshape(len(feats), 100) for k, v in o.items()}
            rows.append({k: (float(v.mean()) if k == "neg" else float(v.median(1).values.median())) for k, v in o.items()})
    save_json(dict(family=args.family, n_feats=len(feats), pairs=len(rows), median={k: float(np.median([r[k] for r in rows])) for k in rows[0]},
                   rows=rows), f"{out_dir}/allmatch_{args.family}.json")


if __name__ == "__main__":
    main()
