"""Fit the frame on token states of the six models reading the same documents.

Each model gets its own mean, units and scale from its states, then one rotation from generalized Procrustes on the
paired positions of every pair of models. Writes frame_token (paper/config/data.yaml).

Usage: python -m paper.experiments.fig2_translation.fit_frame
"""
import torch

import translatent as tl
from paper.common import FIT_ORDER, Log, MODELS, config, path


def main():
    cfg = config("fig2_translation")["frame"]
    log = Log()
    docs, gains = {}, {}
    for m in FIT_ORDER:
        states = torch.load(path("states", model=m), weights_only=False)["fit"][: cfg["fit_documents"]]
        docs[m] = [(r["H"], r["offs"]) for r in states]
        gains[m] = torch.load(path("gains", model=m))["gain"]
    log("states loaded")
    frame = tl.fit_frame(docs, gains=gains, power=cfg["power"], sweeps=cfg["sweeps"], tol=cfg["tol"],
                         layers={m: MODELS[m]["block"] for m in docs})
    log(f"{frame.info['sweeps']} sweeps, last change {frame.info['last_change']:.4f}")
    frame.save(path("frame_token", make=True))


if __name__ == "__main__":
    main()
