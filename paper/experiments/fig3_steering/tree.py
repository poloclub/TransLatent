"""Feature families across dictionary sizes: how a feature at 128 splits into finer features at 256 and 512.

Activations are the mean over the six models. Each feature's parent is the feature of the next smaller dictionary its
activations correlate with most. For each 128-feature root with enough descendants: its children at 256 and
grandchildren at 512, the correlation of each with its parent, whether each is shared by all six models, how often it
fires on windows of the keyword-selected documents, and three top passages per node (from different documents) to label
it by. Roots are ranked by mean edge correlation times the number of grandchildren (capped at 8).
Writes results/main/fig3/trees.json.

Usage: python -m paper.experiments.fig3_steering.tree [--out FILE]
"""
import argparse
import json

import numpy as np
import torch

import translatent as tl
from paper.common import DATA, FIT_ORDER, RESULTS, config, data, path, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=RESULTS / "main/fig3/trees.json")
    args = parser.parse_args()
    cfg = config("fig3_steering")["tree"]
    pcfg = config("fig2_translation")["passages"]
    torch.set_grad_enabled(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    windows = torch.load(path("windows_joint"), weights_only=False, mmap=True)
    wdoc, widx, theme = windows["wdoc"], windows["widx"], windows["is_theme"].to(dev)
    with open(data("corpus", DATA["corpus"]["passages"])) as f:
        docs = json.load(f)["docs"]
    text = lambda p: docs[int(wdoc[p])][int(widx[p]) * pcfg["stride"]:int(widx[p]) * pcfg["stride"] + pcfg["size"]].replace("\n", " ")
    sizes = cfg["sizes"]
    files = {s: torch.load(path("dictionary", frame="joint", size=s), weights_only=False) for s in sizes}
    dicts = {s: tl.Dictionary.load(path("dictionary", frame="joint", size=s)).to(dev) for s in sizes}
    acts = {s: 0 for s in sizes}
    for m in FIT_ORDER:
        z = windows["Z"][m].to(dev)
        for s in sizes:
            acts[s] = acts[s] + dicts[s].encode(z) / len(FIT_ORDER)
        del z
    freq = {s: (acts[s] > 0).float().mean(0).cpu() for s in sizes}

    def corr(a, b):
        a, b = a - a.mean(0), b - b.mean(0)
        return ((a / a.norm(dim=0).clamp_min(1e-9)).T @ (b / b.norm(dim=0).clamp_min(1e-9))).cpu()

    parent = {big: corr(acts[big], acts[small]).max(1) for small, big in zip(sizes, sizes[1:])}

    def top(s, f, n=3):
        seen, out = set(), []
        for p in acts[s][:, f].argsort(descending=True)[:60].tolist():
            if int(wdoc[p]) not in seen:
                seen.add(int(wdoc[p]))
                out.append(text(p))
            if len(out) == n:
                break
        return out

    def node(s, f, edge=None):
        return dict(size=s, feature=int(f), edge=edge, shared=bool(files[s]["core"][f]), weakest_corr=float(files[s]["cmin"][f]),
                    freq=float(freq[s][f]), theme=float((acts[s][:, f] > 0)[theme].float().mean()), top=top(s, f))

    small, mid, big = sizes
    trees = []
    for r in range(small):
        if freq[small][r] < 1e-4:
            continue
        kids = [(int(c), float(parent[mid].values[c])) for c in (parent[mid].indices == r).nonzero()[:, 0] if freq[mid][c] > 1e-4]
        grand = {c: [(int(g), float(parent[big].values[g])) for g in (parent[big].indices == c).nonzero()[:, 0] if freq[big][g] > 1e-4]
                 for c, _ in kids}
        n_grand = sum(len(v) for v in grand.values())
        if len(kids) < cfg["min_children"] or n_grand < cfg["min_grandchildren"]:
            continue
        edges = [v for _, v in kids] + [v for c in grand for _, v in grand[c]]
        shared = [bool(files[small]["core"][r])] + [bool(files[mid]["core"][c]) for c, _ in kids] + \
                 [bool(files[big]["core"][g]) for c in grand for g, _ in grand[c]]
        trees.append(dict(root=node(small, r),
                          kids=[dict(node(mid, c, v), kids=[node(big, g, vg) for g, vg in sorted(grand[c], key=lambda x: -x[1])])
                                for c, v in sorted(kids, key=lambda x: -x[1])],
                          n_kids=len(kids), n_gk=n_grand, mean_edge=float(np.mean(edges)), min_edge=float(np.min(edges)),
                          shared_share=float(np.mean(shared))))
    trees.sort(key=lambda t: -(t["mean_edge"] * min(t["n_gk"], 8)))
    save_json(trees, args.out)
    print(f"{len(trees)} trees")


if __name__ == "__main__":
    main()
