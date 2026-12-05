"""Two standard alternatives to one dictionary in the shared frame, on the same passages.

  ours        the dictionary trained in the frame (train.py), read from every model
  permodel    one TopK dictionary per model, features matched afterwards: for a feature of model a, its best-correlated
              feature in each other model (Matched in Table 2)
  crosscoder  one set of latents with an encoder and a decoder per model, trained with no frame. A latent is read from one
              model alone as TopK(6 enc_m(x_m)).
Every number is on held-out documents, for features with enough firings:
  shared     features whose activations agree at r or more in every pair of models
  fve        variance of a model's state explained from its own code (crosscoder: from the joint code)
  cross_fve  variance of model b explained from model a's code (ours: a's code through the one decoder;
             crosscoder: a's code alone through b's decoder)
Writes results/main/table2/baselines.json (or unpaired_baselines.json) and the crosscoders (paper/config/data.yaml).

Usage: python -m paper.experiments.table2_dictionary.baselines [--frame joint|unpaired] [SIZE ...] [--out FILE]
"""
import argparse

import numpy as np
import torch

import translatent as tl
from paper.baselines import topk, train_crosscoder
from paper.common import FIT_ORDER, RESULTS, Log, config, path, save_json


def fve(x, x_hat):
    return float(1 - ((x - x_hat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())


def unit_columns(a):
    a = a - a.mean(0)
    return a / a.norm(dim=0).clamp_min(1e-9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="*", type=int)
    parser.add_argument("--frame", default="joint", choices=["joint", "unpaired"])
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = config("table2_dictionary")
    k, r, min_firings = cfg["dictionary"]["k"], cfg["shared"]["r"], cfg["shared"]["min_firings"]
    log = Log()
    dev = "cuda"
    windows = torch.load(path(f"windows_{args.frame}"), weights_only=False, mmap=True)
    train = windows["tr"].bool()
    z_train = torch.stack([windows["Z"][m][train] for m in FIT_ORDER], 1).to(dev)     # windows x models x width
    z_test = torch.stack([windows["Z"][m][~train] for m in FIT_ORDER], 1).to(dev)
    variance = z_train.var(0).sum(1)
    n = len(FIT_ORDER)

    def share(acts):
        s = tl.shared_features(dict(enumerate(acts)), r=r, min_firings=min_firings)
        return dict(counted=int(s["counted"].sum()), shared=int(s["shared"].sum()),
                    share=float(s["shared"].sum() / s["counted"].sum()), cmin_median=float(s["weakest"][s["counted"]].median()))

    out = {}
    for size in args.sizes or cfg["baselines"]["sizes"]:
        res = {}
        with torch.no_grad():
            d = tl.Dictionary.load(path("dictionary", frame=args.frame, size=size)).to(dev)
            acts = [d.encode(z_test[:, j]) for j in range(n)]
            res["ours"] = share(acts) | dict(
                fve=float(np.mean([fve(z_test[:, j], d.decode(acts[j])) for j in range(n)])),
                cross_fve=float(np.mean([fve(z_test[:, b], d.decode(acts[a])) for a in range(n) for b in range(n) if a != b])),
                params=sum(v.numel() for v in (d.We, d.Wd, d.b, d.c)))
        log(f"{size} ours: {res['ours']['shared']} of {res['ours']['counted']} shared")

        # one dictionary per model, matched afterwards
        per = [tl.train_topk(z_train[:, j], size, k=k, revive=False) for j in range(n)]
        with torch.no_grad():
            acts = [p.encode(z_test[:, j]) for j, p in enumerate(per)]
            counted = shared = 0
            best = []
            for a in range(n):
                fires = (acts[a] > 0).float().sum(0) >= min_firings
                weakest = torch.full((size,), 2.0, device=dev)
                for b in range(n):
                    if a != b:
                        match = (unit_columns(acts[a]).T @ unit_columns(acts[b])).max(1).values
                        weakest = torch.minimum(weakest, match)
                        best.append(match[fires])
                counted += int(fires.sum())
                shared += int((fires & (weakest >= r)).sum())
            res["permodel"] = dict(counted=counted, shared=shared, share=shared / counted, best_match_median=float(torch.cat(best).median()),
                                   fve=float(np.mean([fve(z_test[:, j], per[j].decode(acts[j])) for j in range(n)])),
                                   params=n * sum(v.numel() for v in (per[0].We, per[0].Wd, per[0].b, per[0].c)))
        log(f"{size} per model, matched afterwards: {shared} of {counted} shared")
        del per, acts

        cc = train_crosscoder(z_train, variance, size, k=k)
        with torch.no_grad():
            joint = topk(torch.einsum("bmd,smd->bs", z_test - cc["b"], cc["We"]) + cc["c"], k)
            solo = [topk(n * (z_test[:, j] - cc["b"][j]) @ cc["We"][:, j].T + cc["c"], k) for j in range(n)]
            norms = cc["Wd"].norm(dim=2)
            res["crosscoder"] = share(solo) | dict(
                fve=float(np.mean([fve(z_test[:, j], cc["b"][j] + joint @ cc["Wd"][:, j]) for j in range(n)])),
                fve_solo=float(np.mean([fve(z_test[:, j], cc["b"][j] + solo[j] @ cc["Wd"][:, j]) for j in range(n)])),
                cross_fve=float(np.mean([fve(z_test[:, b], cc["b"][b] + solo[a] @ cc["Wd"][:, b]) for a in range(n) for b in range(n) if a != b])),
                decoder_norm_min_over_max_median=float((norms.min(1).values / norms.max(1).values).median()),
                params=sum(v.numel() for v in cc.values()))
        log(f"{size} crosscoder: {res['crosscoder']['shared']} of {res['crosscoder']['counted']} shared")
        if args.frame == "joint":
            torch.save({k_: v.cpu() for k_, v in cc.items()}, path("crosscoder", make=True, size=size))
        out[str(size)] = res
        default = "baselines.json" if args.frame == "joint" else "unpaired_baselines.json"
        save_json(out, args.out or RESULTS / "main/table2" / default)


if __name__ == "__main__":
    main()
