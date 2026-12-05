"""How alike two models' activations of the same shared feature are, for the fifteen pairs of different families.

Input: the per-model feature activations saved by neurons.py extract (one file per model, about 8 GB each).
For each pair: the windows both models saw, the correlation of each feature's activations across those windows,
then the median over the features that fire often enough in both models.
Output: results/main/fig4/feature_agreement_families.json (Fig. 4b, top row, different families).

Usage: python -m paper.experiments.fig4_shared_private.feature_agreement [--neurons DIR]
"""
import argparse
import itertools
import json

import numpy as np
import torch

from paper.common import ORDER, RESULTS, data


def correlation(a, b):
    """Pearson correlation of matching columns of a and b."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-9)


def pair_median(fa, fb):
    """Median feature correlation between two models over the windows both saw."""
    keys_a = {tuple(k): i for i, k in enumerate(fa["wkeys"].tolist())}
    keys_b = {tuple(k): i for i, k in enumerate(fb["wkeys"].tolist())}
    common = sorted(set(keys_a) & set(keys_b))
    ia = torch.tensor([keys_a[k] for k in common])
    ib = torch.tensor([keys_b[k] for k in common])
    r = correlation(fa["fact"][ia].float(), fb["fact"][ib].float())
    usable = fa["valid"] & fb["valid"]
    return float(r[usable].median()), len(common), int(usable.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--neurons", default=str(data("neurons")), help="folder with one <model>.pt per model")
    args = parser.parse_args()

    # mmap reads only the tensors we touch, not the whole 8 GB file
    files = {m: torch.load(f"{args.neurons}/{m}.pt", weights_only=False, mmap=True) for m in ORDER}
    pairs = {}
    for a, b in itertools.combinations(ORDER, 2):
        med, windows, features = pair_median(files[a], files[b])
        pairs[f"{a}>{b}"] = dict(median=med, windows=windows, features=features)
        print(f"{a:14s} {b:14s} {med:.4f}  ({windows} windows, {features} features)")

    values = [p["median"] for p in pairs.values()]
    out = dict(median_over_pairs=float(np.median(values)), min=min(values), max=max(values), pairs=pairs)
    print(f"median over {len(pairs)} pairs {out['median_over_pairs']:.4f}")
    with open(RESULTS / "main/fig4/feature_agreement_families.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
