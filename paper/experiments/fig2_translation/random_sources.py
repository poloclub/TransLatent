"""Control: source models with random weights. Their states carry no learned meaning, so translating them should recover
almost none of a receiver's loss.

  fit         attach each random-weight model to the joint frame by one rotation, with the six models held fixed
              (writes frame_random in paper/config/data.yaml; the models are named <model>-rand)
  stitch B    receiver B: positions pairing with every random source get each source's translated states
              (writes results/main/fig2/stitch_random_source/B.json)

Usage: python -m paper.experiments.fig2_translation.random_sources fit
       python -m paper.experiments.fig2_translation.random_sources stitch RECEIVER [--out FILE]
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

import translatent as tl
from paper.common import FIT_ORDER, Log, MODELS, RESULTS, config, load_model, path, save_json


def fit(cfg, log):
    frame = tl.Frame.load(path("frame_joint"))
    docs = {m: [(r["H"], r["offs"]) for r in torch.load(path("states", model=m), weights_only=False)["fit"][: cfg["fit_documents"]]]
            for m in FIT_ORDER}
    for m in cfg["models"]:
        name = f"{m}-rand"
        rows = torch.load(path("random_states", model=m), weights_only=False)["fit"][: cfg["fit_documents"]]
        gain = torch.load(path("random_gains", model=m))["gain"]
        frame = tl.attach(frame, name, dict(docs, **{name: [(r["H"], r["offs"]) for r in rows]}), gain=gain,
                          layer=MODELS[m]["block"])
        log(f"attached {name}")
    frame.save(path("frame_random", make=True))


def stitch(cfg, receiver, out, log):
    torch.set_grad_enabled(False)
    dev = "cuda"
    frame = tl.Frame.load(path("frame_random")).to(dev)
    sources = [f"{m}-rand" for m in cfg["models"]]
    to_b = {a: frame.read_maps[a] @ frame.write_maps[receiver] for a in sources}
    mean_b = frame.mean[receiver]

    sb = torch.load(path("states", model=receiver), weights_only=False)
    ids_fit = torch.cat([torch.tensor(r["ids"][1:]) for r in sb["fit"]])
    h_fit = torch.cat([r["H"][1:].float() for r in sb["fit"]])
    uniq, inv = ids_fit.unique(return_inverse=True)
    table = ((torch.zeros(len(uniq), h_fit.shape[1]).index_add_(0, inv, h_fit) + h_fit.mean(0))
             / (torch.bincount(inv, minlength=len(uniq)).float()[:, None] + 1)).to(dev)
    index = {int(u): i for i, u in enumerate(uniq)}
    fit_mean = h_fit.mean(0).to(dev)
    eval_b = sb["ev"]
    del sb, h_fit
    ev = {a: torch.load(path("random_states", model=a[: -len("-rand")]), weights_only=False)["ev"] for a in sources}

    _, model = load_model(receiver)
    layer = MODELS[receiver]["block"]
    loss = {}
    for i in range(min(cfg["eval_documents"], len(eval_b))):
        rb = eval_b[i]
        match, ok = {}, np.ones(len(rb["ids"]), dtype=bool)
        ok[0] = False
        for a in sources:
            ia, ib = tl.pair_positions(ev[a][i]["offs"], rb["offs"])
            full = np.full(len(rb["ids"]), -1)
            full[ib] = ia
            match[a] = full
            ok &= full >= 1
        if ok.sum() < config("fig2_translation")["stitch"]["min_paired"]:
            continue
        okt = torch.from_numpy(ok).to(dev)
        ids = rb["ids"]
        x = torch.tensor([ids], device=dev)
        rows = okt.nonzero()[:, 0]
        rows = rows[rows < len(ids) - 1]
        score = lambda logits: float(F.cross_entropy(logits[:-1].float(), x[0, 1:], reduction="none")[rows].mean())
        with tl.capture(model, layer) as seen:
            logits = model(x).logits[0]
        own = seen["states"][0].float()
        idx = torch.tensor([index.get(int(ids[p]), -1) for p in okt.nonzero()[:, 0].tolist()], device=dev)
        tb = table[idx.clamp_min(0)].clone()
        tb[idx < 0] = fit_mean
        conds = {"tokonly": tb}
        for a in sources:
            ha = ev[a][i]["H"][torch.from_numpy(match[a][ok])].to(dev).float()
            conds[f"hub_gsqrt:{a}"] = mean_b + (ha - frame.mean[a]) @ to_b[a]
        mean_states = mean_b.expand(len(own), -1).clone()
        mean_states[0] = own[0]
        with tl.stitch(model, layer, mean_states):
            result = {"native": score(logits), "mean": score(model(x).logits[0])}
        names = list(conds)
        batch = own[None].repeat(len(names), 1, 1)
        for k, name in enumerate(names):
            batch[k, okt] = conds[name]
        with tl.stitch(model, layer, batch):
            logits_all = model(x.expand(len(names), -1)).logits
        for k, name in enumerate(names):
            result[name] = score(logits_all[k])
        for name, v in result.items():
            loss.setdefault(name, []).append(v)
    out = out or RESULTS / "main/fig2/stitch_random_source" / f"{receiver}.json"
    save_json(dict(mode="src", B=receiver, sources=sources, n_docs=len(loss["native"]), per_doc_loss=loss), out)
    log(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "stitch"])
    parser.add_argument("receiver", nargs="?", choices=list(MODELS))
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = config("fig2_translation")["random_sources"]
    log = Log()
    if args.stage == "fit":
        fit(cfg, log)
    else:
        stitch(cfg, args.receiver, args.out, log)


if __name__ == "__main__":
    main()
