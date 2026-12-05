"""Train the shared dictionary: one TopK dictionary on the passage states of all six models pooled, in one frame.

Trained on the training windows. Each dictionary file also keeps, per feature, statistics over all windows that later
experiments read (the tree, steering): firing rate (mean over models), weakest correlation between two models' activations,
whether it is shared (fires and weakest correlation at least r), and its precision and recall on windows of the
keyword-selected documents. Writes the dictionary file for each size (paper/config/data.yaml).

Usage: python -m paper.experiments.table2_dictionary.train [--frame joint|unpaired] [SIZE ...]
"""
import argparse
import itertools

import torch

import translatent as tl
from paper.common import FIT_ORDER, Log, config, path


def feature_stats(d, windows, r, chunk=32768):
    """Per-feature statistics over all windows, accumulated in chunks."""
    dev = d.Wd.device
    n_models, size = len(FIT_ORDER), d.size
    pairs = list(itertools.combinations(range(n_models), 2))
    s1 = torch.zeros(n_models, size, dtype=torch.float64, device=dev)
    s2 = torch.zeros(n_models, size, dtype=torch.float64, device=dev)
    cross = torch.zeros(len(pairs), size, dtype=torch.float64, device=dev)
    fires = torch.zeros(n_models, size, dtype=torch.float64, device=dev)
    on_theme = torch.zeros(size, dtype=torch.float64, device=dev)
    on_all = torch.zeros(size, dtype=torch.float64, device=dev)
    theme = windows["is_theme"].to(dev).double()
    n = len(theme)
    for i in range(0, n, chunk):
        acts = torch.stack([d.encode(windows["Z"][m][i:i + chunk].to(dev)) for m in FIT_ORDER]).double()
        s1 += acts.sum(1)
        s2 += (acts ** 2).sum(1)
        for k, (a, b) in enumerate(pairs):
            cross[k] += (acts[a] * acts[b]).sum(0)
        on = (acts > 0).double()
        fires += on.sum(1)
        share_on = on.mean(0)                     # windows x features: share of models in which it fires
        on_theme += (share_on * theme[i:i + chunk, None]).sum(0)
        on_all += share_on.sum(0)
    mean = s1 / n
    var = s2 / n - mean ** 2
    corr = torch.stack([(cross[k] / n - mean[a] * mean[b]) / (var[a] * var[b]).sqrt().clamp_min(1e-18)
                        for k, (a, b) in enumerate(pairs)])
    freq = (fires / n).mean(0)
    weakest = corr.min(0).values
    return dict(freq=freq.float().cpu(), cmin=weakest.float().cpu(), core=((freq > 1e-4) & (weakest >= r)).cpu(),
                prec=(on_theme / on_all.clamp_min(1e-9)).float().cpu(), recl=(on_theme / theme.sum()).float().cpu())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="*", type=int)
    parser.add_argument("--frame", default="joint", choices=["joint", "unpaired"])
    args = parser.parse_args()
    cfg = config("table2_dictionary")
    dcfg = cfg["dictionary"]
    log = Log()
    windows = torch.load(path(f"windows_{args.frame}"), weights_only=False, mmap=True)
    train = windows["tr"].bool()
    x = torch.cat([windows["Z"][m][train] for m in FIT_ORDER])
    if args.frame == "unpaired":
        x = x.to(torch.bfloat16)   # the run with no paired text trained in bfloat16 with the bias from the first rows
    for size in args.sizes or dcfg["sizes"]:
        d = tl.train_topk(x, size, k=dcfg["k"], epochs=dcfg["epochs"], batch=dcfg["batch"], lr=dcfg["lr"],
                          bias_rows=dcfg["bias_rows"][args.frame])
        with torch.no_grad():
            stats = feature_stats(d, windows, cfg["shared"]["r"])
        torch.save(dict(sae=dict(We=d.We.cpu(), Wd=d.Wd.cpu(), b=d.b.cpu(), c=d.c.cpu()), k=d.k, **stats),
                   path("dictionary", make=True, frame=args.frame, size=size))
        log(f"{size} features trained; {int(stats['core'].sum())} shared over all windows")


if __name__ == "__main__":
    main()
