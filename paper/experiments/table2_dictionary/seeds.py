"""Seed variation of Table 2: every row retrained with three seeds.

Rows: ours (the dictionary in the joint frame), unpaired (the same in the frame fitted with no paired text), permodel
(matched afterwards) and crosscoder, scored as baselines.py on held-out documents. All seeds of a row use the same trainer,
so seed 0 here is a retraining, not the stored dictionary. Also reported: how often a seed-0 feature comes back in another
seed (its best-correlated feature there, at 0.7 or more), split for ours and unpaired by whether it is shared by all six.
Writes results/main/table2/seeds.json.

Usage: python -m paper.experiments.table2_dictionary.seeds [SIZE ...] [--out FILE]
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


def best_match(a0, a1):
    """For each column of a0, its highest correlation with any column of a1."""
    return (unit_columns(a0).T @ unit_columns(a1)).max(1).values


def recurrence(match, mask=None):
    m = match if mask is None else match[mask]
    return dict(n=int(len(m)), at07=float((m >= 0.7).float().mean()) if len(m) else float("nan"),
                median=float(m.median()) if len(m) else float("nan"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="*", type=int)
    parser.add_argument("--out", default=RESULTS / "main/table2/seeds.json")
    args = parser.parse_args()
    cfg = config("table2_dictionary")
    k, r, min_firings = cfg["dictionary"]["k"], cfg["shared"]["r"], cfg["shared"]["min_firings"]
    seeds, sizes = cfg["seeds"]["seeds"], args.sizes or cfg["table_sizes"]
    log = Log()
    dev = "cuda"
    n = len(FIT_ORDER)
    out = {}

    def put(size, name, row):
        out.setdefault(str(size), {})[name] = row
        save_json(out, args.out)
        log(f"{size} {name}: share {[round(100 * x, 1) for x in row['share']]}")

    for name in ("ours", "unpaired"):
        windows = torch.load(path("windows_joint" if name == "ours" else "windows_unpaired"), weights_only=False, mmap=True)
        train = windows["tr"].bool()
        x = torch.cat([windows["Z"][m][train] for m in FIT_ORDER]).to(dev).to(torch.bfloat16)
        z_test = [windows["Z"][m][~train].to(dev) for m in FIT_ORDER]
        for size in sizes:
            row = dict(share=[], counted=[], shared=[], fve=[], recur=[], recur_shared=[], recur_unshared=[])
            ref = None
            for seed in seeds:
                d = tl.train_topk(x, size, k=k, seed=seed, bias_rows=cfg["seeds"]["bias_rows"])
                with torch.no_grad():
                    acts = [d.encode(z) for z in z_test]
                    s = tl.shared_features(dict(enumerate(acts)), r=r, min_firings=min_firings)
                    row["share"].append(float(s["shared"].sum() / s["counted"].sum()))
                    row["counted"].append(int(s["counted"].sum()))
                    row["shared"].append(int(s["shared"].sum()))
                    row["fve"].append(float(np.mean([fve(z, d.decode(a)) for z, a in zip(z_test, acts)])))
                    mean_act = sum(acts) / n
                    if ref is None:
                        ref = (mean_act, s["counted"], s["shared"])
                    else:
                        match = best_match(ref[0], mean_act)
                        row["recur"].append(recurrence(match, ref[1]))
                        row["recur_shared"].append(recurrence(match, ref[2]))
                        row["recur_unshared"].append(recurrence(match, ref[1] & ~ref[2]))
            put(size, name, row)
        del x

        if name != "ours":
            continue
        z_train = torch.stack([windows["Z"][m][train] for m in FIT_ORDER], 1).to(dev)
        variance = z_train.var(0).sum(1)
        z_stack = torch.stack(z_test, 1)
        for size in sizes:
            row = dict(share=[], counted=[], shared=[], fve=[], recur=[])
            ref = None
            for seed in seeds:
                per = [tl.train_topk(z_train[:, j], size, k=k, seed=seed, revive=False) for j in range(n)]
                with torch.no_grad():
                    acts = [p.encode(z_stack[:, j]) for j, p in enumerate(per)]
                    counted = shared = 0
                    for a in range(n):
                        fires = (acts[a] > 0).float().sum(0) >= min_firings
                        weakest = torch.full((size,), 2.0, device=dev)
                        for b in range(n):
                            if a != b:
                                weakest = torch.minimum(weakest, best_match(acts[a], acts[b]))
                        counted += int(fires.sum())
                        shared += int((fires & (weakest >= r)).sum())
                    row["share"].append(shared / counted)
                    row["counted"].append(counted)
                    row["shared"].append(shared)
                    row["fve"].append(float(np.mean([fve(z_stack[:, j], per[j].decode(acts[j])) for j in range(n)])))
                    if ref is None:
                        ref = acts
                    else:
                        rec = [recurrence(best_match(ref[j], acts[j]), (ref[j] > 0).float().sum(0) >= min_firings) for j in range(n)]
                        row["recur"].append(dict(n=sum(x_["n"] for x_ in rec), at07=float(np.mean([x_["at07"] for x_ in rec])),
                                                 median=float(np.mean([x_["median"] for x_ in rec]))))
            put(size, "permodel", row)

            row = dict(share=[], counted=[], shared=[], fve=[], recur=[])
            ref = None
            for seed in seeds:
                cc = train_crosscoder(z_train, variance, size, k=k, seed=seed)
                with torch.no_grad():
                    joint = topk(torch.einsum("bmd,smd->bs", z_stack - cc["b"], cc["We"]) + cc["c"], k)
                    solo = [topk(n * (z_stack[:, j] - cc["b"][j]) @ cc["We"][:, j].T + cc["c"], k) for j in range(n)]
                    s = tl.shared_features(dict(enumerate(solo)), r=r, min_firings=min_firings)
                    row["share"].append(float(s["shared"].sum() / s["counted"].sum()))
                    row["counted"].append(int(s["counted"].sum()))
                    row["shared"].append(int(s["shared"].sum()))
                    row["fve"].append(float(np.mean([fve(z_stack[:, j], cc["b"][j] + joint @ cc["Wd"][:, j]) for j in range(n)])))
                    if ref is None:
                        ref = joint
                    else:
                        row["recur"].append(recurrence(best_match(ref, joint), (ref > 0).float().sum(0) >= min_firings))
            put(size, "crosscoder", row)


if __name__ == "__main__":
    main()
