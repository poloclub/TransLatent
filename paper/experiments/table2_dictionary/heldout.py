"""Count the features all six models share, on held-out documents only.

For every dictionary of a frame: features that fire on enough held-out windows, those shared by all six (weakest pairwise
activation correlation at least r), the median of that correlation, the same count with the windows of one model shifted
(a null that should be zero), and the variance explained by all features and by the shared ones alone.
Writes results/main/table2/sizes.json (joint frame) or unpaired_sizes.json.

Usage: python -m paper.experiments.table2_dictionary.heldout [--frame joint|unpaired] [--out FILE]
"""
import argparse
import itertools

import torch

import translatent as tl
from paper.common import FIT_ORDER, RESULTS, Log, config, path, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", default="joint", choices=["joint", "unpaired"])
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = config("table2_dictionary")
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    windows = torch.load(path(f"windows_{args.frame}"), weights_only=False, mmap=True)
    held = ~windows["tr"].bool()
    z = {m: windows["Z"][m][held].to(dev) for m in FIT_ORDER}
    sizes = cfg["dictionary"]["sizes"] if args.frame == "joint" else cfg["unpaired"]["sizes"]
    out = {}
    for size in sizes:
        d = tl.Dictionary.load(path("dictionary", frame=args.frame, size=size)).to(dev)
        acts = {m: d.encode(z[m]) for m in FIT_ORDER}
        s = tl.shared_features(acts, r=cfg["shared"]["r"], min_firings=cfg["shared"]["min_firings"])
        counted, shared = s["counted"], s["shared"]
        a = list(acts.values())
        # null: the same test with one model's windows shifted by half, so no window is matched with itself
        null = torch.stack([tl.dictionary.correlation(a[i], a[j].roll(len(a[j]) // 2, 0))
                            for i, j in itertools.combinations(range(len(a)), 2)]).min(0).values
        fve = lambda mask: sum(float(1 - ((z[m] - d.decode(acts[m] * mask)) ** 2).sum() / ((z[m] - z[m].mean(0)) ** 2).sum())
                               for m in FIT_ORDER) / len(FIT_ORDER)
        out[str(size)] = dict(counted=int(counted.sum()), shared=int(shared.sum()), share=float(shared.sum() / counted.sum()),
                              cmin_median=float(s["weakest"][counted].median()), null_shared=int((counted & (null >= cfg["shared"]["r"])).sum()),
                              fve=fve(torch.ones(size, device=dev)), fve_shared=fve(shared.float()), windows=int(held.sum()))
        r = out[str(size)]
        log(f"{size}: {r['shared']} of {r['counted']} shared ({r['share']:.3f}); FVE {r['fve']:.3f}")
    default = "sizes.json" if args.frame == "joint" else "unpaired_sizes.json"
    save_json(out, args.out or RESULTS / "main/table2" / default)


if __name__ == "__main__":
    main()
