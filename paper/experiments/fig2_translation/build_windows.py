"""The passage windows every model shares, read into a frame.

A window is kept when it has enough tokens in every model. Window 0 of each document is dropped, because it holds the
first token, whose state is an outlier in several models. Each model's coordinates are centred on its own mean over
training windows. Documents whose index is divisible by heldout_every are held out.
Writes windows_token or windows_joint (paper/config/data.yaml): Z (per model), wdoc, widx, tr (training) and is_theme.

Usage: python -m paper.experiments.fig2_translation.build_windows {token,joint}
"""
import argparse
import json

import torch

import translatent as tl
from paper.common import DATA, Log, config, data, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("frame", choices=["token", "joint"])
    args = parser.parse_args()
    cfg = config("fig2_translation")["passages"]
    log = Log()
    torch.set_grad_enabled(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    frame = tl.Frame.load(path(f"frame_{args.frame}"))
    models = frame.models
    passages = {m: torch.load(path("passages", model=m), mmap=True) for m in models}
    keep = torch.stack([passages[m]["count"] >= cfg["min_tokens"] for m in models]).all(0)
    keep[:, 0] = False
    wdoc, widx = keep.nonzero()[:, 0], keep.nonzero()[:, 1]
    train = wdoc % cfg["heldout_every"] != 0

    z = {}
    for m in models:
        u = frame.read(m, passages[m]["means"][keep].to(dev))
        z[m] = (u - u[train.to(dev)].mean(0)).cpu()
        log(f"{m}: {len(wdoc)} windows in the frame")

    with open(data("corpus", DATA["corpus"]["passages"])) as f:
        theme = torch.tensor(json.load(f)["theme"])
    torch.save(dict(Z=z, wdoc=wdoc, widx=widx, tr=train, is_theme=theme[wdoc]), path(f"windows_{args.frame}", make=True))
    log(f"{len(wdoc)} windows, {int(train.sum())} for training; windows of themed documents {float(theme[wdoc].float().mean()):.3f}")


if __name__ == "__main__":
    main()
