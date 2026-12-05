"""Appendix A2.2.7: a rotation fitted to facts (the Plato's Key report) against TransLatent, Tables M11 to M14.

M11  the report's seven pairs under its protocol: swap success of every map fitted on fact keys, at the layers where
     the rotation does best on validation swaps
M12  every map fitted on fact keys or on documents, tested on the swap test and on the documents
M13  our six models: every map at the half-depth blocks, and each map at its own best depth
M14  each of our 30 pairs, each map at its own best depth

Reads results/appendix/fact_fitted_rotation/ and prints the tables as markdown. With --summary FILE it also writes the
per-pair summary that Table M13 cites (the stored copy is frameswap_summary.json).

Usage: python -m paper.tables.fact_fitted_rotation [--summary FILE]
"""
import argparse
import json
from math import comb

import numpy as np

from paper.common import FIT_ORDER, config, result

FOLDER = "appendix/fact_fitted_rotation"
NAME = {"gemma2-9b": "Gemma 2 9B", "llama31-8b": "Llama 3.1 8B", "falcon3-7b": "Falcon3 7B", "qwen25-7b": "Qwen2.5 7B",
        "qwen25-1.5b": "Qwen2.5 1.5B", "qwen35-9b": "Qwen3.5 9B", "granite41-8b": "Granite 4.1 8B", "olmo3-7b": "OLMo 3 7B",
        "ministral3-8b": "Ministral 3 8B", "apertus-8b": "Apertus 8B", "gemma4-12b": "Gemma 4 12B"}
KEY_MAPS = ("ridge", "ridge_s", "ridge_c", "white")
SIX_PAIRS = [(a, b) for a in FIT_ORDER for b in FIT_ORDER if a != b]


def reported():
    """{(source, receiver): (self-swap, rotation)} as printed in the report."""
    return {(a, b): (s, r) for a, b, s, r in config("fact_fitted_rotation")["reported_pairs"]}


def pair(a, b):
    return result(f"{FOLDER}/pair_{a}__{b}.json")


def frameswap(a, b):
    return result(f"{FOLDER}/frameswap_{a}__{b}.json")


def at_half_depth(p):
    """The fit-by-test results of a six-model pair, which are at the half-depth blocks only."""
    return p["two_by_two"][next(iter(p["two_by_two"]))]


def f3(x):
    return f"{x:.3f}".replace("-", "−")


def marked(t, k):
    """A map's success, with an arrow when it differs from the rotation's (McNemar p < 0.05)."""
    s = f3(t[k]["acc"])
    if t[k]["mcnemar_p_vs_rot"] < 0.05:
        s += "↑" if t[k]["acc"] > t["rot"]["acc"] else "↓"
    return s


def mcnemar(x, y):
    """Exact two-sided McNemar test on paired successes."""
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def table_m11(out):
    rep = reported()
    out += ["| Pair (source → receiver) | Facts, train / test swaps | Layers (depth) | Reported: self / rotation | Self | Rotation | "
            "Ridge | Ridge, rescaled | Ridge, recoloured | Whitened rotation | Shuffled control |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    counts = {k: [0, 0, 0] for k in KEY_MAPS}      # above, no difference, below the rotation
    rows = {k: [] for k in ("self", "rot", *KEY_MAPS, "shuf", "rep_self", "rep_rot")}
    for (a, b), (rs, rr) in rep.items():
        p = pair(a, b)
        t, (la, lb) = p["test"]["rot_layers"], p["best_layers"]["rot"]
        depth = p["two_by_two"][f"{la},{lb}"]["depth"]
        out.append(f"| {NAME[a]} → {NAME[b]} | {p['n_train']:,} / {p['n_test_swaps']:,} | {la}, {lb} ({depth[0]:.2f}, {depth[1]:.2f}) | "
                   f"{rs:.2f} / {rr:.2f} | {f3(t['self']['acc'])} | **{f3(t['rot']['acc'])}** | "
                   + " | ".join(marked(t, k) for k in KEY_MAPS) + f" | {f3(t['shuf']['acc'])} |")
        for k in KEY_MAPS:
            significant = t[k]["mcnemar_p_vs_rot"] < 0.05
            counts[k][0 if significant and t[k]["acc"] > t["rot"]["acc"] else 2 if significant else 1] += 1
        for k in ("self", "rot", *KEY_MAPS, "shuf"):
            rows[k].append(t[k]["acc"])
        rows["rep_self"].append(rs)
        rows["rep_rot"].append(rr)
    m = {k: float(np.mean(v)) for k, v in rows.items()}
    out += [f"| **Mean of 7** | | | {m['rep_self']:.2f} / {m['rep_rot']:.2f} | {f3(m['self'])} | **{f3(m['rot'])}** | "
            + " | ".join(f3(m[k]) for k in KEY_MAPS) + f" | {f3(m['shuf'])} |",
            "| Above / no difference / below the rotation | | | | | | " + " | ".join("/".join(map(str, counts[k])) for k in KEY_MAPS) + " | |"]
    return dict(means=m, counts=counts)


def table_m12(out):
    cells = {}
    for a, b in reported():
        p = pair(a, b)
        la, lb = p["best_layers"]["rot"]
        t = p["two_by_two"][f"{la},{lb}"]
        for k, v in t["swap"].items():
            cells.setdefault(("reported", "swap", k), []).append(v["acc"])
        for k, v in t["doc_recovery"].items():
            cells.setdefault(("reported", "documents", k), []).append(v)
    for a, b in SIX_PAIRS:
        t = at_half_depth(pair(a, b))
        for k, v in t["swap"].items():
            cells.setdefault(("six", "swap", k), []).append(v["acc"])
        for k, v in t["doc_recovery"].items():
            cells.setdefault(("six", "documents", k), []).append(v)
    means = {k: float(np.mean(v)) for k, v in cells.items()}
    cell = lambda *k: f3(means[k]) if k in means else ""
    out += ["| Map | Fitted on | Swap test, their 7 pairs | Documents, their 7 pairs | Swap test, our 30 pairs | Documents, our 30 pairs |",
            "|---|---|---|---|---|---|"]
    rows = [("Rotation + one scale (the reported map)", "fact keys", "key:rot", "key:rot"), ("Ridge", "fact keys", "key:ridge", "key:ridge"),
            ("Ridge, rescaled", "fact keys", "key:ridge_s", "key:ridge_s"), ("Ridge, recoloured", "fact keys", "key:ridge_c", "key:ridge_c"),
            ("Whitened rotation", "fact keys", "key:white", "key:white"),
            ("Rotation + one scale", "documents", "doc:rot_doc", "doc:rot_doc"), ("Ridge", "documents", "doc:ridge_doc", "doc:ridge"),
            ("**TransLatent (joint frame)**", "documents", None, "doc:hub"), ("Ridge on tokens and passages", "documents", None, "doc:ridgej")]
    for label, fitted, kr, k6 in rows:
        theirs = f"{cell('reported', 'swap', kr)} | {cell('reported', 'documents', kr)}" if kr else "— | —"
        out.append(f"| {label} | {fitted} | {theirs} | {cell('six', 'swap', k6)} | {cell('six', 'documents', k6)} |")
    out.append(f"| Self-swap (ceiling of the swap test) | | {cell('reported', 'swap', 'self')} | | {cell('six', 'swap', 'self')} | |")
    return means


def six_rows():
    """One row per pair of our six models: each map at the half-depth blocks and at its own best depth."""
    rows = []
    for a, b in SIX_PAIRS:
        f, p = frameswap(a, b), pair(a, b)
        t = at_half_depth(p)["swap"]
        rows.append(dict(A=a, B=b, fb=f["test"]["frame_best"]["acc"], fbs=f["test"]["frame_best"]["self"], fbd=f["best_frac"],
                         fbl=f["test"]["frame_best"]["layers"], kr=f["key_rot"]["acc"], krs=f["key_rot"]["self"], krl=f["key_rot"]["layers"],
                         pv=f["mcnemar_frame_best_vs_key_rot"], j50=t["doc:hub"]["acc"], r50=t["key:rot"]["acc"], rs50=t["key:ridge_s"]["acc"],
                         rd50=t["key:ridge"]["acc"], s50=t["self"]["acc"], t50=f["test"]["frame_at_fixed"]["acc"],
                         ntest=p["n_test_swaps"], ntrain=p["n_train"]))
    return rows


def table_m13(out):
    rows = six_rows()
    z = {k: np.array([r[k] for r in rows]) for k in ("fb", "fbs", "kr", "krs", "pv", "j50", "r50", "rs50", "rd50", "s50", "t50", "ntest", "ntrain")}
    granite = np.array([r["A"] == "granite41-8b" for r in rows])
    groups = (np.ones(len(rows), bool), granite, ~granite)

    def significant(a, b, m):
        win = int(((a > b) & (z["pv"] < 0.05) & m).sum())
        loss = int(((a < b) & (z["pv"] < 0.05) & m).sum())
        return win, int(m.sum()) - win - loss, loss

    def margin(a, b, m, th=0.02):
        return int(((a > b + th) & m).sum()), int(((abs(a - b) <= th) & m).sum()), int(((a < b - th) & m).sum())

    lines = [("*Same layers (50% depth)*", None),
             ("Self-swap", lambda m: f3(z["s50"][m].mean())),
             ("Rotation fitted on fact keys (the reported map)", lambda m: f3(z["r50"][m].mean())),
             ("Ridge fitted on fact keys", lambda m: f3(z["rd50"][m].mean())),
             ("Ridge fitted on fact keys, rescaled", lambda m: f3(z["rs50"][m].mean())),
             ("**TransLatent (joint frame), no facts**", lambda m: "**" + f3(z["j50"][m].mean()) + "**"),
             ("TransLatent vs the fact-fitted rotation: better / within 0.02 / worse", lambda m: " / ".join(map(str, margin(z["j50"], z["r50"], m)))),
             ("*Each map at its own best depth (chosen on validation swaps)*", None),
             ("Rotation fitted on fact keys", lambda m: f3(z["kr"][m].mean())),
             ("… share of self-swap at its layers", lambda m: f"{(z['kr'] / z['krs'])[m].mean():.2f}"),
             ("TransLatent, token-only refit at each depth, no facts", lambda m: f3(z["fb"][m].mean())),
             ("… share of self-swap at its layers", lambda m: f"{(z['fb'] / z['fbs'])[m].mean():.2f}"),
             ("TransLatent vs the fact-fitted rotation: better / no difference / worse (McNemar p < 0.05)",
              lambda m: " / ".join(map(str, significant(z["fb"], z["kr"], m))))]
    out += ["| | All 30 pairs | Granite 4.1 as source (5) | Other sources (25) |", "|---|---|---|---|"]
    for label, fn in lines:
        out.append(f"| {label} | | | |" if fn is None else f"| {label} | " + " | ".join(fn(m) for m in groups) + " |")
    depths = [r["fbd"] for r in rows]
    return dict(z=z, granite=granite, half_depth_margin=margin(z["j50"], z["r50"], groups[0]),
                best_depth_significant=significant(z["fb"], z["kr"], groups[0]),
                token_only_at_half=float(z["t50"].mean()), joint_above_token_only=int((z["j50"] > z["t50"]).sum()),
                train_facts=(int(z["ntrain"].min()), int(z["ntrain"].max())), test_swaps=(int(z["ntest"].min()), int(z["ntest"].max())),
                best_depths={d: depths.count(d) for d in sorted(set(depths))})


def table_m14(out):
    out += ["| Source → receiver | TransLatent: depth, layers | TransLatent | Self there | Fact-fitted rotation: layers | "
            "Fact-fitted rotation | Self there | McNemar p |", "|---|---|---|---|---|---|---|---|"]
    for r in six_rows():
        out.append(f"| {NAME[r['A']]} → {NAME[r['B']]} | {r['fbd']:.2f}: {r['fbl'][0]}, {r['fbl'][1]} | {f3(r['fb'])} | {f3(r['fbs'])} | "
                   f"{r['krl'][0]}, {r['krl'][1]} | {f3(r['kr'])} | {f3(r['krs'])} | {r['pv']:.1g} |")


def summary():
    """The per-pair summary cited under Table M13."""
    rows = []
    for a, b in SIX_PAIRS:
        f, t = frameswap(a, b), at_half_depth(pair(a, b))
        rows.append(dict(A=a, B=b, frame_best=f["test"]["frame_best"]["acc"], frame_best_self=f["test"]["frame_best"]["self"],
                         frame_best_depth=f["best_frac"], frame_token_50=f["test"]["frame_at_fixed"]["acc"], key_rot_best=f["key_rot"]["acc"],
                         key_rot_best_self=f["key_rot"]["self"], mcnemar=f["mcnemar_frame_best_vs_key_rot"],
                         joint_frame_50=t["swap"]["doc:hub"]["acc"], key_rot_50=t["swap"]["key:rot"]["acc"],
                         key_ridge_s_50=t["swap"]["key:ridge_s"]["acc"], self_50=t["swap"]["self"]["acc"],
                         doc_joint_frame=t["doc_recovery"]["doc:hub"], doc_key_rot=t["doc_recovery"]["key:rot"]))
    return rows


def numbers():
    """Every table, as markdown lines, and the numbers the appendix quotes."""
    m11, m12, m13, m14 = [], [], [], []
    return dict(m11=table_m11(m11), m12=table_m12(m12), m13=table_m13(m13), lines=dict(m11=m11, m12=m12, m13=m13, m14=m14),
                m14=table_m14(m14))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", help="also write the per-pair summary of Table M13 to this file")
    args = parser.parse_args()
    n = numbers()
    titles = dict(m11="Table M11. The reported pairs under the reported protocol.", m12="Table M12. Fitted on one task, tested on both.",
                  m13="Table M13. Our six models.", m14="Table M14. Each of the 30 pairs, each map at its own best depth.")
    for k, title in titles.items():
        print(f"{title}\n\n" + "\n".join(n["lines"][k]) + "\n")
    s = n["m13"]
    print(f"Token-only frame at half depth: {f3(s['token_only_at_half'])}; the joint frame is higher in {s['joint_above_token_only']} of 30 pairs.")
    print(f"Fitting facts {s['train_facts'][0]:,} to {s['train_facts'][1]:,}, test swaps {s['test_swaps'][0]:,} to {s['test_swaps'][1]:,}.")
    print(f"TransLatent's best depth per pair: {s['best_depths']}")
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(summary(), f, indent=0)


if __name__ == "__main__":
    main()
