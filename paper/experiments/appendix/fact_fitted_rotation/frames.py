"""TransLatent refitted at each depth searched, from token positions only, for the swap test at other depths.

Passage windows exist only at half depth, so at every other depth the frame is the token frame: one mean, units, scale
and rotation per model, fitted on the paired token positions of the 125 fitting documents with generalized Procrustes
(Qwen3.5 as reference, 30 sweeps, no early stop). The same refit at the frame blocks is compared with the joint frame:
the cosine between the two frames' translations on paired fitting tokens.
Reads the fact_documents states of the six models (extract.py --documents). Writes the frames to the fact_frames path
and frames6.json (blocks, last sweep's change and the comparison) in the results folder.

Usage: python -m paper.experiments.appendix.fact_fitted_rotation.frames [--out-dir DIR] [--only DEPTH ...]
"""
import argparse
import itertools
import json
from pathlib import Path

import torch

import translatent as tl
from paper.common import FIT_ORDER, MODELS, Log, config, path
from paper.experiments.appendix.fact_fitted_rotation.protocol import CFG, OUT, depth_layers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=OUT)
    parser.add_argument("--only", type=float, nargs="+", help="refit only these depths (a quick check)")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    log = Log()
    docs = {m: torch.load(path("fact_documents", model=m), weights_only=False) for m in FIT_ORDER}
    frames, info = {}, {}
    for frac in (args.only or CFG["depths"]) + ["fixed"]:
        layer = {m: MODELS[m]["block"] if frac == "fixed" else depth_layers(docs[m]["n_layers"], [frac])[0] for m in FIT_ORDER}
        documents = {m: [(r["H"][layer[m]], r["offs"]) for r in docs[m]["fit"]] for m in FIT_ORDER}
        gains = {m: docs[m]["gains"][layer[m]] for m in FIT_ORDER}
        frame = tl.fit_frame(documents, gains=gains, width=config("models")["frame_width"], reference=FIT_ORDER[0], sweeps=30, tol=None)
        frames[frac] = dict(layer=layer, mu=frame.mean, read=frame.read_maps, write=frame.write_maps)
        info[str(frac)] = dict(layer=layer, last_change=frame.info["last_change"])
        log(f"frame at {frac}: blocks {layer}, last sweep's change {frame.info['last_change']:.2e}")
    # the token-only refit at the frame blocks against the joint frame, on paired fitting tokens
    joint, fixed = tl.Frame.load(path("frame_joint")), frames["fixed"]
    check = {}
    for a, b in itertools.permutations(FIT_ORDER, 2):
        x = torch.cat([r["H"][MODELS[a]["block"]][1:] for r in docs[a]["fit"][:20]]).cuda().float()
        refit = (x - fixed["mu"][a].cuda()) @ (fixed["read"][a].cuda() @ fixed["write"][b].cuda())
        stored = joint.translate(a, b, x.cpu()).cuda() - joint.mean[b].cuda()
        check[f"{a}>{b}"] = float(torch.nn.functional.cosine_similarity(refit, stored, dim=1).mean())
    info["check_vs_joint_frame_cos"] = check
    log(f"token-only refit against the joint frame at the frame blocks: mean cosine {sum(check.values()) / len(check):.3f}")
    torch.save(frames, path("fact_frames", make=True))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(out / "frames6.json", "w"), indent=1)


if __name__ == "__main__":
    main()
