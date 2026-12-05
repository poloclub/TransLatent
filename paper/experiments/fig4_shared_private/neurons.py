"""Do two models compute a shared dictionary feature with the same MLP neurons?

  extract NAME   one model (a frame model, another size, or a fine-tune, read through its base model's frame maps and
                 tokenizer) on the first documents of the dictionary corpus.
     windows     200 characters, stride 100; window 0 dropped; kept when this model has at least 8 tokens in it
     features    shared features of the 512-feature dictionary with a firing rate between 1% and 10% (the same list for
                 every model); a feature that fires on fewer than 5 of this model's windows is marked invalid for it
     neurons     every MLP neuron of blocks 0 to the frame's block. Each neuron's exact contribution to a feature in a window
                 is its window-mean activation times (its write vector . the feature's read direction). For models with a
                 norm after the MLP (OLMo 3, Gemma 4) the activation is scaled per token by that norm's factor, which keeps
                 the contribution exact; write vectors include that norm's weight, Granite's residual multiplier and Gemma 4's
                 layer scalars of later blocks. The first document checks that activations @ writes reproduces the MLP output.
     per feature the 300 neurons whose contribution differs most between windows where it fires and where it does not.
                 Stored for those: block and index, window activations (z-scored), write directions in the frame (norm 64).
     Writes the neurons file for NAME (paper/config/data.yaml).
  extract NAME --all
     instead: for every other model with a neurons file (and this model's fine-tunes), the top 100 neurons of that model per
     feature are matched against every neuron of this model. Reported: the best correlation of window activations (fire)
     and the cosine of the two write directions in the frame (write), also sign-aware (fire_abs, write_signed: a neuron
     that is anticorrelated and writes the opposite direction does the same thing), and the chance level of the best match
     (this model's neurons on other windows). Writes results/main/fig4/neurons[_other_sizes]/allmatch_NAME.json.
  compare        for every ordered pair of frame models and every model with its first fine-tune, the top-100 neurons of one
                 matched among the top 300 of the other, and for each base and fine-tune the correlation of the feature's own
                 activations. Writes results/main/fig4/neurons/compare.json.
  featcorr       for every fine-tune in paper/config/models.yaml with a neurons file, the correlation of each feature's own
                 activations in the base model and the fine-tune over the windows both kept, and its median over features.
                 Writes results/main/fig4/neurons/featcorr_finetunes.json.

Usage: python -m paper.experiments.fig4_shared_private.neurons extract NAME [--all]
       python -m paper.experiments.fig4_shared_private.neurons compare
       python -m paper.experiments.fig4_shared_private.neurons featcorr
"""
import argparse
import itertools
import json

import numpy as np
import torch

import translatent as tl
from paper.common import ALL_MODELS, DATA, FIT_ORDER, FINETUNES, OTHER_SIZES, RESULTS, Log, config, data, path, save_json
from paper.mlp import block_scales, mlp_input, mlp_writes

dev = "cuda"
STATS = ("fire", "write", "fire_rand", "write_rand", "write_best", "same_index", "shared_top")


def correlation(a, b):
    return tl.dictionary.correlation(a, b)


def model_of(name):
    """(repository id, base model) for a frame model, another size or a fine-tune."""
    if name in FINETUNES:
        return FINETUNES[name]
    return ALL_MODELS[name]["hf"], name


def extract(name, all_neurons, cfg, log, out_dir):
    from transformers import AutoTokenizer
    repo, base = model_of(name)
    spec = ALL_MODELS[base]
    layer = spec["block"]
    frame = tl.Frame.load(path("frame_other_sizes" if base in OTHER_SIZES else "frame_joint"))
    mean, read = frame.mean[base].to(dev), frame.read_maps[base].to(dev)
    stored = torch.load(path("dictionary", frame="joint", size=cfg["size"]), weights_only=False)
    d = tl.Dictionary.load(path("dictionary", frame="joint", size=cfg["size"])).to(dev)
    lo, hi = cfg["firing_rate"]
    feats = (stored["core"] & (stored["freq"] >= lo) & (stored["freq"] <= hi)).nonzero()[:, 0]
    n_feat = len(feats)
    with open(data("corpus", DATA["corpus"]["passages"])) as f:
        docs = json.load(f)["docs"][: cfg["documents"]]
    tok = AutoTokenizer.from_pretrained(spec["hf"], revision=spec.get("revision"))
    bos = tl.start_token(tok, spec["bos"])
    model = tl.load_lm(repo, dtype=torch.bfloat16, device_map=dev, revision=spec.get("revision") if repo == spec["hf"] else None).eval()
    bl = tl.blocks(model)
    post = hasattr(bl[0], "post_feedforward_layernorm")          # OLMo 3 and Gemma 4 have a norm after the MLP
    log(f"{name} ({repo}) through the frame of {base}, block {layer} of {len(bl)}; norm after the MLP: {post}")

    # write vectors as they reach the state after the frame's block
    later = [1.0] * (layer + 1)                                  # product of the stream scales of later blocks
    for l in range(layer - 1, -1, -1):
        later[l] = later[l + 1] * block_scales(bl[l + 1])[0]
    writes = [mlp_writes(bl[l]) for l in range(layer + 1)]
    sizes = [w.shape[0] for w in writes]
    offsets = np.cumsum([0] + sizes)
    reads = read @ d.We[feats.to(dev)].T                         # width x features: the stream direction each feature reads
    gain = [(writes[l] * later[l]) @ reads for l in range(layer + 1)]

    cap, check = {"act": {}, "f": {}}, {"on": True, "mid": {}, "out": {}}
    first = lambda o: o[0] if isinstance(o, tuple) else o
    for l in range(layer + 1):
        b = bl[l]
        b.mlp.down_proj.register_forward_pre_hook(lambda m, a, l=l: cap["act"].__setitem__(l, a[0][0]))
        if post:
            b.post_feedforward_layernorm.register_forward_pre_hook(lambda m, a, l=l: cap["f"].__setitem__(
                l, torch.rsqrt(a[0][0].float().pow(2).mean(-1) + getattr(m, "variance_epsilon", getattr(m, "eps", 0.0)))))
        mlp_input(b).register_forward_pre_hook(lambda m, a, kw, l=l: check["mid"].__setitem__(l, (a[0] if a else next(iter(kw.values())))[0].float())
                                               if check["on"] else None, with_kwargs=True)
        b.register_forward_hook(lambda m, i, o, l=l: check["out"].__setitem__(l, first(o)[0].float()) if check["on"] else None)
    bl[layer].register_forward_hook(lambda m, i, o: cap.__setitem__("h", first(o)[0]))

    def activation(l, o):
        a = cap["act"][l][o:].float()
        return a * cap["f"][l][o:, None] if post else a

    n_win = cfg["windows"]
    max_windows = len(docs) * (n_win - 1)
    acts_buf = [torch.zeros(max_windows, n, dtype=torch.float16) for n in sizes]   # every neuron, held in CPU memory
    state_buf = torch.zeros(max_windows, mean.shape[0])
    keys, w_count = [], 0
    with torch.no_grad():
        for di, text in enumerate(docs):
            enc = tok(text, add_special_tokens=False, truncation=True, max_length=cfg["max_tokens"], return_offsets_mapping=True)
            ids, starts = list(enc["input_ids"]), [x[0] for x in enc["offset_mapping"]]
            if len(ids) < 3:
                continue
            model(torch.tensor([([bos] if bos is not None else []) + ids], device=dev))
            o = 1 if bos is not None else 0
            if check["on"]:
                errors = []
                for l in range(layer + 1):
                    added = (check["out"][l] - block_scales(bl[l])[0] * check["mid"][l])[o:]
                    if o == 0:
                        added = added[1:]
                    rebuilt = (activation(l, o) @ writes[l])[(0 if o else 1):]
                    errors.append(float((rebuilt - added).norm() / added.norm().clamp_min(1e-9)))
                log(f"check: relative error of activations @ writes against the MLP output, worst block {max(errors):.3f}")
                check["on"] = False
            w = torch.tensor(starts, device=dev) // cfg["stride"]
            count = torch.zeros(n_win, device=dev)
            members = []
            for shift in (0, 1):
                ok = ((w - shift) >= 0) & ((w - shift) < n_win)
                members.append(((w - shift)[ok], ok))
                count.index_add_(0, (w - shift)[ok], torch.ones(int(ok.sum()), device=dev))
            keep = count >= cfg["min_tokens"]
            keep[0] = False
            kept = keep.nonzero()[:, 0]
            if len(kept) == 0:
                continue
            total = torch.zeros(n_win, mean.shape[0], device=dev)
            h = cap["h"][o:].float()
            for wi, ok in members:
                total.index_add_(0, wi, h[ok])
            state_buf[w_count:w_count + len(kept)] = (total[kept] / count[kept, None]).cpu()
            for l in range(layer + 1):
                a = activation(l, o)
                total = torch.zeros(n_win, sizes[l], device=dev)
                for wi, ok in members:
                    total.index_add_(0, wi, a[ok])
                acts_buf[l][w_count:w_count + len(kept)] = (total[kept] / count[kept, None]).half().cpu()
            keys += [(di, int(k)) for k in kept.tolist()]
            w_count += len(kept)
            if di % 100 == 0:
                log(f"{name}: document {di + 1} of {len(docs)}, {w_count} windows")
    del model, bl
    keys = torch.tensor(keys)

    # frame coordinates and feature activations of this model's windows
    u = (state_buf[:w_count].to(dev) - mean) @ read
    centre = u.mean(0)
    act = d.encode(u - centre)[:, feats.to(dev)]
    on = (act > 0).float()
    n_on = on.sum(0)
    valid = (n_on >= cfg["min_on"]) & (n_on <= w_count - cfg["min_on"])

    # per feature: the neurons whose contribution differs most between windows where it fires and where it does not
    diff = torch.zeros(n_feat, offsets[-1], device=dev)
    for l in range(layer + 1):
        a = acts_buf[l][:w_count].to(dev).float()
        s_on = on.T @ a
        diff[:, offsets[l]:offsets[l + 1]] = (s_on / n_on.clamp_min(1)[:, None] - (a.sum(0) - s_on) / (w_count - n_on).clamp_min(1)[:, None]) * gain[l].T
        del a, s_on
    diff[~valid] = 0
    dtop, top = diff.topk(cfg["top_neurons"], dim=1)
    off_t = torch.tensor(offsets, device=dev)
    top_l = torch.bucketize(top, off_t[1:], right=True)
    top_j = top - off_t[top_l]

    def write_directions(idx):
        """Unit write directions in the frame of neurons given by global index."""
        out = torch.zeros(len(idx), read.shape[1], device=dev)
        blk = torch.bucketize(idx, off_t[1:], right=True)
        for l in range(layer + 1):
            m = blk == l
            if bool(m.any()):
                out[m] = ((writes[l][idx[m] - offsets[l]] * later[l]) @ read).float()
        return out / out.norm(dim=1, keepdim=True).clamp_min(1e-9)

    if all_neurons:
        allmatch(name, base, keys, valid, acts_buf, w_count, offsets, layer, write_directions, log, out_dir)
        return

    wact = torch.zeros(n_feat, cfg["top_neurons"], w_count, dtype=torch.float16)
    whub = torch.zeros(n_feat, cfg["top_neurons"], read.shape[1], dtype=torch.float16)
    for l in range(layer + 1):
        m = top_l == l
        if not bool(m.any()):
            continue
        j = top_j[m]
        a = acts_buf[l][:w_count].to(dev).float()[:, j]
        a = a - a.mean(0)
        wact[m.cpu()] = (a / a.pow(2).mean(0).sqrt().clamp_min(1e-12)).T.half().cpu()
        wh = (writes[l][j] * later[l]) @ read
        whub[m.cpu()] = (wh / wh.norm(dim=1, keepdim=True).clamp_min(1e-12) * 64).half().cpu()
    torch.save(dict(name=name, hf=repo, base=base, L=layer, n_docs=len(docs), neurons_per_block=sizes, feats=feats, valid=valid.cpu(),
                    wkeys=keys, top_l=top_l.cpu(), top_j=top_j.cpu(), dtop=dtop.cpu(), dsum=diff.sum(1).cpu(), dpos=diff.clamp_min(0).sum(1).cpu(),
                    wact=wact, whub=whub, fact=act.half().cpu(), n_on=n_on.cpu(), cmean=centre.cpu(), rawact=False),
               path("neurons", make=True, name=name))
    log(f"{name}: {w_count} windows, {int(valid.sum())} of {n_feat} features usable")


def allmatch(name, base, keys, valid, acts_buf, w_count, offsets, layer, write_directions, log, out_dir):
    """Match the top 100 neurons of every other model against every neuron of this one."""
    res = {}
    key_b = (keys[:, 0] * 64 + keys[:, 1]).numpy()
    others = [m for m in FIT_ORDER if m != name] if name in FIT_ORDER else []
    others += [f for f, (_, b) in FINETUNES.items() if b == name]
    for a in others:
        if not path("neurons", name=a).exists():
            continue
        sa = torch.load(path("neurons", name=a), weights_only=False, mmap=True)
        _, ia, ib = np.intersect1d((sa["wkeys"][:, 0] * 64 + sa["wkeys"][:, 1]).numpy(), key_b, return_indices=True)
        ok = (torch.as_tensor(sa["valid"]).bool() & valid.cpu()).nonzero()[:, 0]
        nf = len(ok)
        ia_t, ib_t = torch.from_numpy(ia), torch.from_numpy(ib)
        xa = sa["wact"][ok][:, :100][:, :, ia_t].reshape(nf * 100, -1).to(dev).float()
        wa = sa["whub"][ok][:, :100].reshape(nf * 100, -1).to(dev).float()
        del sa
        xa = xa - xa.mean(1, keepdim=True)
        xa = xa / xa.norm(dim=1, keepdim=True).clamp_min(1e-9)
        wa = wa / wa.norm(dim=1, keepdim=True).clamp_min(1e-9)
        best = torch.full((nf * 100,), -2.0, device=dev)
        best_idx = torch.zeros(nf * 100, dtype=torch.long, device=dev)
        best_abs = torch.full((nf * 100,), -1.0, device=dev)
        abs_idx = torch.zeros_like(best_idx)
        abs_sign = torch.ones(nf * 100, device=dev)
        null, null_abs = torch.full((nf * 100,), -2.0, device=dev), torch.full((nf * 100,), -1.0, device=dev)
        for l in range(layer + 1):
            zb = acts_buf[l][:w_count][ib_t].to(dev).float()
            zb = zb - zb.mean(0)
            zb = zb / zb.norm(dim=0).clamp_min(1e-9)
            for s in range(0, nf * 100, 8192):
                sl = slice(s, s + 8192)
                c = xa[sl] @ zb
                v, j = c.max(1)
                up = v > best[sl]
                best[sl] = torch.where(up, v, best[sl])
                best_idx[sl] = torch.where(up, offsets[l] + j, best_idx[sl])
                va, ja = c.abs().max(1)
                up = va > best_abs[sl]
                sign = torch.sign(c.gather(1, ja[:, None])[:, 0])
                best_abs[sl] = torch.where(up, va, best_abs[sl])
                abs_idx[sl] = torch.where(up, offsets[l] + ja, abs_idx[sl])
                abs_sign[sl] = torch.where(up, sign, abs_sign[sl])
                # chance level: this model's neurons on other windows (rolled by half)
                cn = xa[sl] @ zb.roll(zb.shape[0] // 2, 0)
                null[sl] = torch.maximum(null[sl], cn.max(1).values)
                null_abs[sl] = torch.maximum(null_abs[sl], cn.abs().max(1).values)
            del zb
        w1 = (wa * write_directions(best_idx)).sum(1)
        w2 = (wa * write_directions(abs_idx)).sum(1) * abs_sign
        med = lambda t: float(t.reshape(nf, 100).median(1).values.median())
        res[a] = dict(n_feats=nf, windows=len(ia), fire=med(best), write=med(w1), fire_abs=med(best_abs), write_signed=med(w2),
                      negative_share=float((abs_sign < 0).float().mean()), fire_null=med(null), fire_abs_null=med(null_abs))
        log(f"top 100 of {a} against every neuron of {name}: fire {res[a]['fire_abs']:.3f}, write {res[a]['write_signed']:.3f}")
    folder = "neurons_other_sizes" if base in OTHER_SIZES else "neurons"
    save_json(res, f"{out_dir or RESULTS / 'main/fig4' / folder}/allmatch_{name}.json")


def compare(cfg, log, out_dir):
    def unit_rows(x):
        x = x - x.mean(-1, keepdim=True)
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    first_ft = {m: f"{m}-it" for m in FIT_ORDER if f"{m}-it" in FINETUNES}
    names = [m for m in FIT_ORDER + list(first_ft.values()) if path("neurons", name=m).exists()]
    s = {m: torch.load(path("neurons", name=m), weights_only=False, mmap=True) for m in names}
    feats = s[names[0]]["feats"]
    pairs = [("families", a, b) for a, b in itertools.permutations([m for m in FIT_ORDER if m in s], 2)]
    for m, ft in first_ft.items():
        if m in s and ft in s:
            pairs += [("lineage", m, ft), ("lineage", ft, m)]
    gen = torch.Generator(device=dev).manual_seed(0)
    top, n, n_rand = cfg["top_neurons"], 100, 20
    r = torch.arange(n, device=dev)
    rows, featcorr, n_shared = [], {}, {}
    for group, a, b in pairs:
        ka, kb = (s[a]["wkeys"][:, 0] * 64 + s[a]["wkeys"][:, 1]).numpy(), (s[b]["wkeys"][:, 0] * 64 + s[b]["wkeys"][:, 1]).numpy()
        _, ia, ib = np.intersect1d(ka, kb, return_indices=True)
        ia, ib = torch.from_numpy(ia), torch.from_numpy(ib)
        n_shared[f"{a}>{b}"] = len(ia)
        ok = s[a]["valid"] & s[b]["valid"]
        if group == "lineage" and a in FIT_ORDER:
            cc = correlation(s[a]["fact"][ia].float().to(dev), s[b]["fact"][ib].float().to(dev)).cpu()
            featcorr[f"{a}>{b}"] = dict(median=float(cc[ok].median()), per_feature={int(feats[i]): float(cc[i]) for i in ok.nonzero()[:, 0]})
        for fi in ok.nonzero()[:, 0].tolist():
            xa = unit_rows(s[a]["wact"][fi, :n][:, ia].to(dev).float())
            xb = unit_rows(s[b]["wact"][fi][:, ib].to(dev).float())
            ha, hb = s[a]["whub"][fi, :n].to(dev).float(), s[b]["whub"][fi].to(dev).float()
            ha, hb = ha / ha.norm(dim=1, keepdim=True).clamp_min(1e-9), hb / hb.norm(dim=1, keepdim=True).clamp_min(1e-9)
            c, sim = xa @ xb.T, ha @ hb.T
            j = c.argmax(1)
            rnd = torch.randint(0, top, (n, n_rand), device=dev, generator=gen)
            ida = s[a]["top_l"][fi].to(dev) * 2 ** 20 + s[a]["top_j"][fi].to(dev)
            idb = s[b]["top_l"][fi].to(dev) * 2 ** 20 + s[b]["top_j"][fi].to(dev)
            rows.append(dict(f=int(feats[fi]), a=a, b=b, group=group, fire=float(c[r, j].median()), write=float(sim[r, j].median()),
                             fire_rand=float(c.gather(1, rnd).median()), write_rand=float(sim.gather(1, rnd).median()),
                             write_best=float(sim.max(1).values.median()), same_index=float((ida[:n] == idb[j]).float().mean()),
                             shared_top=len(set(ida[:n].tolist()) & set(idb[:n].tolist())) / n))
        log(f"{group} {a} > {b}: {len(ia)} shared windows")
    med = lambda rs: {k: float(np.median([x[k] for x in rs])) for k in STATS} | {"rows": len(rs)}
    groups = {g: med([x for x in rows if x["group"] == g]) for g in ("families", "lineage") if any(x["group"] == g for x in rows)}
    by_pair = {f"{a}>{b}": med([x for x in rows if x["a"] == a and x["b"] == b]) | {"group": g, "windows": n_shared[f"{a}>{b}"]}
               for g, a, b in pairs if any(x["a"] == a and x["b"] == b for x in rows)}
    if featcorr:
        groups["lineage"]["feature_corr"] = float(np.median([v["median"] for v in featcorr.values()]))
    save_json(dict(models=names, n_docs={m: s[m]["n_docs"] for m in names}, windows={m: len(s[m]["wkeys"]) for m in names},
                   feats=feats.tolist(), topn=top, n=n, rawact=False, usable={m: int(s[m]["valid"].sum()) for m in names},
                   median=groups, by_pair=by_pair, feature_corr=featcorr, rows=rows), f"{out_dir or RESULTS / 'main/fig4/neurons'}/compare.json")


def featcorr(log, out_dir):
    """Median correlation of a shared feature's activations between each fine-tune and its base model."""
    out = {}
    for ft, (_, base) in FINETUNES.items():
        if not (path("neurons", name=ft).exists() and path("neurons", name=base).exists()):
            log(f"{ft}: no neurons file, skipped")
            continue
        a, b = (torch.load(path("neurons", name=m), weights_only=False, mmap=True) for m in (base, ft))
        ka, kb = (a["wkeys"][:, 0] * 64 + a["wkeys"][:, 1]).numpy(), (b["wkeys"][:, 0] * 64 + b["wkeys"][:, 1]).numpy()
        _, ia, ib = np.intersect1d(ka, kb, return_indices=True)
        ok = a["valid"] & b["valid"]
        cc = correlation(a["fact"][torch.from_numpy(ia)].float().to(dev), b["fact"][torch.from_numpy(ib)].float().to(dev)).cpu()
        out[f"{base}>{ft}"] = dict(median=float(cc[ok].median()), n_features=int(ok.sum()), windows=len(ia))
        log(f"{base} > {ft}: median feature correlation {out[f'{base}>{ft}']['median']:.3f} on {len(ia)} windows")
    save_json(out, f"{out_dir or RESULTS / 'main/fig4/neurons'}/featcorr_finetunes.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["extract", "compare", "featcorr"])
    parser.add_argument("name", nargs="?")
    parser.add_argument("--all", action="store_true", help="match against every neuron of NAME instead of extracting")
    parser.add_argument("--out-dir", help="where the JSON results go (default: under results/main/fig4/)")
    args = parser.parse_args()
    cfg = config("fig4_shared_private")["neurons"]
    log = Log()
    torch.set_grad_enabled(False)
    if args.stage == "extract":
        extract(args.name, args.all, cfg, log, args.out_dir)
    elif args.stage == "compare":
        compare(cfg, log, args.out_dir)
    else:
        featcorr(log, args.out_dir)


if __name__ == "__main__":
    main()
