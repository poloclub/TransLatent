"""Rotate the token frame once more so token states and passage states agree together.

Generalized Procrustes inside the frame on a weighted mix of token cross-moments (the fit documents) and passage
cross-moments (training windows), starting at the identity, for a fixed number of sweeps.
Writes frame_joint (paper/config/data.yaml).

Usage: python -m paper.experiments.fig2_translation.fit_joint
"""
import torch

import translatent as tl
from paper.common import Log, config, path


def main():
    cfg = config("fig2_translation")["joint"]
    log = Log()
    frame = tl.Frame.load(path("frame_token"))
    docs = {}
    for m in frame.models:
        states = torch.load(path("states", model=m), weights_only=False)["fit"][: cfg["fit_documents"]]
        docs[m] = [(r["H"], r["offs"]) for r in states]
    windows = torch.load(path("windows_token"), weights_only=False, mmap=True)
    train = windows["tr"].bool()
    passages = {m: windows["Z"][m][train] for m in frame.models}
    log(f"{int(train.sum())} training windows")
    joint = tl.refine_joint(frame, docs, passages, weight=cfg["weight"], sweeps=cfg["sweeps"])
    log(f"{joint.info['joint_sweeps']} sweeps, last change {joint.info['joint_last_change']:.4f}")
    joint.save(path("frame_joint", make=True))


if __name__ == "__main__":
    main()
