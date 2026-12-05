"""Attach other sizes of the same families to the joint frame, one rotation each, with the six models held fixed.

Needs their token states (fig2_translation/extract_states.py MODEL, for each model in other_sizes of models.yaml).
Writes frame_other_sizes (paper/config/data.yaml).

Usage: python -m paper.experiments.fig4_shared_private.attach_other_sizes
"""
import torch

import translatent as tl
from paper.common import FIT_ORDER, OTHER_SIZES, Log, config, path


def main():
    n = config("fig2_translation")["random_sources"]["fit_documents"]
    log = Log()
    frame = tl.Frame.load(path("frame_joint"))
    docs = {m: [(r["H"], r["offs"]) for r in torch.load(path("states", model=m), weights_only=False)["fit"][:n]] for m in FIT_ORDER}
    for name, spec in OTHER_SIZES.items():
        rows = torch.load(path("states", model=name), weights_only=False)["fit"][:n]
        gain = torch.load(path("gains", model=name))["gain"]
        frame = tl.attach(frame, name, dict(docs, **{name: [(r["H"], r["offs"]) for r in rows]}), gain=gain, layer=spec["block"])
        log(f"attached {name}")
    frame.save(path("frame_other_sizes", make=True))


if __name__ == "__main__":
    main()
