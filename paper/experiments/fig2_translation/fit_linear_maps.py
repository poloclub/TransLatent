"""The ridge baseline: a ridge regression from each model's states to each other model's, on paired text.

Fitted on every paired position of the fit documents. The penalty is chosen on the documents whose index mod 4 is 2,
then the map is refitted on all of them. Writes one ridge file per directed pair (paper/config/data.yaml).

With --passages, the map is fitted on the token pairs and the passage pairs together, as the joint frame is: the
training windows of the dictionary (raw window means) are added, each part's moments divided by its own total energy
and the two parts weighted equally. The penalty is chosen the same way, on token positions. The map is applied to
token states with the token means. Writes the ridge_passages files.

Usage: python -m paper.experiments.fig2_translation.fit_linear_maps [SOURCE TARGET] [--passages]
"""
import argparse
import itertools

import torch

import translatent as tl
from paper.baselines import TokenRidge
from paper.common import ORDER, Log, config, path


def training_windows(models, dev, chunk=20000):
    """Raw passage states of the dictionary's training windows, kept as build_windows.py keeps them."""
    cfg = config("fig2_translation")["passages"]
    passages = {m: torch.load(path("passages", model=m), mmap=True) for m in ORDER}
    keep = torch.stack([passages[m]["count"] >= cfg["min_tokens"] for m in ORDER]).all(0)
    keep[:, 0] = False
    wdoc, widx = keep.nonzero()[:, 0], keep.nonzero()[:, 1]
    train = wdoc % cfg["heldout_every"] != 0
    wdoc, widx = wdoc[train], widx[train]
    return {m: torch.cat([passages[m]["means"][wdoc[i:i + chunk], widx[i:i + chunk]] for i in range(0, len(wdoc), chunk)]).to(dev)
            for m in models}


def centred_moments(x, y=None, chunk=16384):
    """Mean of x, and x'x (or x'y and y's total energy) after centring each on its own mean, in float64."""
    mx = sum(x[i:i + chunk].double().sum(0) for i in range(0, len(x), chunk)) / len(x)
    if y is None:
        return mx, sum((x[i:i + chunk].double() - mx).T @ (x[i:i + chunk].double() - mx) for i in range(0, len(x), chunk))
    my = sum(y[i:i + chunk].double().sum(0) for i in range(0, len(y), chunk)) / len(y)
    xy = sum((x[i:i + chunk].double() - mx).T @ (y[i:i + chunk].double() - my) for i in range(0, len(x), chunk))
    yy = sum(float(((y[i:i + chunk].double() - my) ** 2).sum()) for i in range(0, len(y), chunk))
    return xy, yy


def with_passages(ridge, pxx, pxy, pyy, penalties):
    """The ridge map of token and passage pairs together. ridge holds the token statistics (before solve)."""
    def joint(s):
        mx, my, cxx, cxy = TokenRidge._centred(s)
        syy = s["yy"] - s["n"] * (my * my).sum()
        st, sp = 1 / float(cxx.trace() * syy) ** 0.5, 1 / float(pxx.trace() * pyy) ** 0.5
        return mx, my, 0.5 * st * cxx + 0.5 * sp * pxx, 0.5 * st * cxy + 0.5 * sp * pxy

    train, val = ridge.stats["train"], ridge.stats["val"]
    mx, my, cxx, cxy = joint(train)
    scores = [TokenRidge._r2(TokenRidge._solve(cxx, cxy, lam), mx, my, val) for lam in penalties]
    best = max(range(len(scores)), key=scores.__getitem__)
    mx, my, cxx, cxy = joint({k: train[k] + val[k] for k in ("xx", "xy", "sx", "sy", "yy", "n")})
    return dict(W=TokenRidge._solve(cxx, cxy, penalties[best]).float().cpu(), mx=mx.float().cpu(), my=my.float().cpu(),
                lam=penalties[best], val_r2=scores[best])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pair", nargs="*", help="one source and one target; all 30 pairs when left out")
    parser.add_argument("--passages", action="store_true", help="fit on token and passage pairs together")
    args = parser.parse_args()
    cfg = config("fig2_translation")["ridge"]
    log = Log()
    pairs = [tuple(args.pair)] if args.pair else list(itertools.permutations(ORDER, 2))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = {m for p in pairs for m in p}
    states = {m: torch.load(path("states", model=m), weights_only=False)["fit"] for m in models}
    if args.passages:
        windows = training_windows(models, dev)
        moments = {m: centred_moments(windows[m])[1] for m in {a for a, _ in pairs}}
        log(f"{len(next(iter(windows.values())))} training windows")

    for a, b in pairs:
        ridge = TokenRidge(states[a][0]["H"].shape[1], states[b][0]["H"].shape[1], device=dev, penalties=cfg["penalties"])
        for ra, rb in zip(states[a], states[b]):
            ia, ib = tl.pair_positions(ra["offs"], rb["offs"])
            if len(ia) < cfg["min_paired"]:
                continue
            x, y = ra["H"][ia].to(dev).float(), rb["H"][ib].to(dev).float()
            ridge.add(x, y, val=ra["d"] % 4 == 2)
        if args.passages:
            out = with_passages(ridge, moments[a], *centred_moments(windows[a], windows[b]), cfg["penalties"])
            torch.save(out, path("ridge_passages", make=True, source=a, target=b))
        else:
            ridge.solve()
            out = dict(W=ridge.W.to(torch.bfloat16).cpu(), mx=ridge.mx.cpu(), my=ridge.my.cpu(), lam=ridge.lam, val_r2=ridge.val_r2)
            torch.save(out, path("ridge", make=True, source=a, target=b))
        log(f"{a} -> {b}: penalty {out['lam']}, validation R2 {out['val_r2']:.3f}")


if __name__ == "__main__":
    main()
