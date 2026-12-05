"""95% intervals for each row of Fig. 2 from resampling the 125 held-out documents.

Within a row, one resample of the documents is applied to every pair, and recovery is recomputed from the resampled
losses.
Reads results/main/fig2/ and writes results/main/fig2/bootstrap.json. Runs on a CPU.

Usage: python -m paper.experiments.fig2_translation.bootstrap [--out FILE]
"""
import argparse

import numpy as np

from paper.common import ORDER, RESULTS, config, result, save_json

# row: (results folder, key in per_doc_loss); {A} is the source
ROWS = {
    "loss-trained stitch": ("stitch", "trainedu:{A}"),
    "TransLatent (paired text)": ("stitch", "hub_gsqrt:{A}"),
    "ridge regression (token states)": ("stitch", "ridge:{A}"),
    "TransLatent (no paired text, token states)": ("stitch_unpaired", "unp:{A}"),
    "VecMap (no paired text, token states)": ("stitch_vecmap", "vecmap:{A}"),
    "token identity": ("stitch", "tokonly"),
    "other document": ("stitch", "other_gsqrt"),
    # added after the others, so their resamples are unchanged
    "ridge regression (token + passage states)": ("stitch_ridge_passages", "ridgej:{A}"),
    "TransLatent (five sources pooled)": ("stitch", "avg_gsqrt:"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=RESULTS / "main/fig2/bootstrap.json")
    args = parser.parse_args()
    cfg = config("fig2_translation")["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    out = {}
    for name, (folder, key) in ROWS.items():
        cells = []      # (native, mean, mapped) per-document losses for each directed pair, or each receiver
        for b in ORDER:
            losses = {k: np.array(v, float) for k, v in result(f"main/fig2/{folder}/{b}.json")["per_doc_loss"].items()
                      if isinstance(v, list) and v and not k.startswith("_")}
            if "{A}" in key:
                keys = [key.format(A=a) for a in ORDER if a != b]
            elif key.endswith(":"):
                # the pooled condition: its name lists the five sources in the order the run used
                keys = [k for k in losses if k.startswith(key) and k.count("+") == len(ORDER) - 2]
            else:
                keys = [key]
            cells += [(losses["native"], losses["mean"], losses[k]) for k in keys]
        n = min(len(c[0]) for c in cells)
        recovery = lambda idx: np.mean([(m[idx].mean() - x[idx].mean()) / (m[idx].mean() - nat[idx].mean()) for nat, m, x in cells])
        boots = [recovery(rng.integers(0, n, n)) for _ in range(cfg["resamples"])]
        out[name] = dict(mean=float(recovery(np.arange(n))), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                         cells=len(cells), docs=int(n))
        print(f"{name:34s} {out[name]['mean']:.3f}  [{out[name]['lo']:.3f}, {out[name]['hi']:.3f}]")
    save_json(out, args.out)


if __name__ == "__main__":
    main()
