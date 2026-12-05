"""TransLatent on the swap test at its best depth, against the rotation fitted to facts at its best layers.

For each source A of the receiver B, the same facts, splits and swaps as pairs.py (the same seeds; the counts are checked
against pair_A__B.json). At every depth searched, the token frame refitted there (frames.py) translates A's keys into
B, and the depth with the best validation success is scored on the test swaps, with B's self-swap at the same blocks.
The frame at half depth is scored as well. Against the rotation at its own best layers (from pair_A__B.json), on the
same test swaps, with an exact McNemar test.
Writes frameswap_SOURCE__RECEIVER.json in the results folder.

Usage: python -m paper.experiments.appendix.fact_fitted_rotation.frame_swap RECEIVER [--out-dir DIR] [--pairs-dir DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from paper.common import FIT_ORDER, Log, path
from paper.experiments.appendix.fact_fitted_rotation.pairs import DEV, Receiver
from paper.experiments.appendix.fact_fitted_rotation.protocol import CFG, OUT, facts, make_swaps, mcnemar, split_of


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receiver", choices=FIT_ORDER)
    parser.add_argument("--out-dir", default=OUT)
    parser.add_argument("--pairs-dir", default=OUT, help="where pairs.py wrote its results")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    log = Log()
    frames = torch.load(path("fact_frames"), weights_only=False)
    fs = facts()
    rec = Receiver(args.receiver, fs)
    b = rec.name
    split = np.array([split_of(f["subject"]) for f in fs])
    relations = np.array([f["rel"] for f in fs])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for a in [m for m in FIT_ORDER if m != b]:
        ka = torch.load(path("fact_keys", model=a))
        both = (ka["recall"] & rec.known).numpy()
        v1, v2 = make_swaps(np.nonzero(both & (split == "val"))[0], rec.answers, relations, CFG["val_swaps"], 1)
        t1, t2 = make_swaps(np.nonzero(both & (split == "test"))[0], rec.answers, relations, CFG["test_swaps"], 2)
        pair = json.load(open(Path(args.pairs_dir) / f"pair_{a}__{b}.json"))
        assert pair["n_val_swaps"] == len(v1) and pair["n_test_swaps"] == len(t1)

        def translated(frac, donors):
            f = frames[frac]
            la, lb = f["layer"][a], f["layer"][b]
            x = ka["keys"][torch.from_numpy(donors), la].to(DEV).float()
            t = f["read"][a].to(DEV) @ f["write"][b].to(DEV)
            return la, lb, f["mu"][b].to(DEV) + (x - f["mu"][a].to(DEV)) @ t

        val = {}
        for frac in CFG["depths"]:
            _, lb, new = translated(frac, v1)
            val[frac] = float(rec.swaps(lb, v1, v2, new)[0].float().mean())
        best = max(val, key=val.get)
        out = dict(A=a, B=b, val=val, best_frac=best, test={})
        for tag, frac in (("frame_best", best), ("frame_at_fixed", 0.5)):
            la, lb, new = translated(frac, t1)
            success = rec.swaps(lb, t1, t2, new)[0]
            own = rec.swaps(lb, t1, t2, rec.keys(lb)[torch.from_numpy(t1).to(DEV)])[0]
            out["test"][tag] = dict(frac=frac, layers=[la, lb], acc=float(success.float().mean()), self=float(own.float().mean()),
                                    succ=success.numpy().astype(int).tolist())
        rot = pair["test"]["rot_layers"]
        out["key_rot"] = dict(layers=pair["best_layers"]["rot"], acc=rot["rot"]["acc"], self=rot["self"]["acc"], succ=rot["rot"]["succ"])
        out["key_best_other"] = {k: rot[k]["acc"] for k in ("ridge", "ridge_s", "ridge_c", "white")}
        out["mcnemar_frame_best_vs_key_rot"] = mcnemar(np.array(out["test"]["frame_best"]["succ"], bool), np.array(rot["rot"]["succ"], bool))
        json.dump(out, open(out_dir / f"frameswap_{a}__{b}.json", "w"))
        fb = out["test"]["frame_best"]
        log(f"{a} -> {b}: frame at {best} {fb['layers']}: {fb['acc']:.3f} (self {fb['self']:.3f}) | rotation at {out['key_rot']['layers']}: "
            f"{rot['rot']['acc']:.3f} | McNemar p {out['mcnemar_frame_best_vs_key_rot']:.3g} | frame at half depth {out['test']['frame_at_fixed']['acc']:.3f}")


if __name__ == "__main__":
    main()
