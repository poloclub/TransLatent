"""Table 1: meaning carried from one model to another.

Facts: a fact the source model knows and the receiver does not. The source reads the prompt, its states are
translated into the receiver, and we read the rank of the true answer in the receiver's next-token prediction.
Photographs: Gemma 4, Ministral 3 or Qwen3.5 sees a photograph. Its states are translated into a text-only receiver,
which writes a description. CLIP ranks the right photograph among 100 from that description.

Each cell is top-1 or top-10 accuracy, averaged over model pairs (30 for facts, 9 for photographs), with the
standard error over pairs. Differences against the baselines use a bootstrap over pairs.

Usage: python -m paper.tables.table1
"""
import glob

import numpy as np

from paper.common import RESULTS, result

# (row, facts key, photographs key). None marks a row that does not apply to that test.
ROWS = [
    ("Receiver's own states", "own", None),
    ("Source's description", None, "A_caption"),
    ("Other content", "unrelated_hub", "unrelated_rot"),
    ("Token-state ridge", "A_ridge", "full_ridge"),
    ("Loss-trained stitch", "A_trained", "full_trained"),
    ("TransLatent", "A_hub", "full_rot"),
]
OURS = "TransLatent"


def fact_scores():
    """{facts key: {"top1": [one value per pair], "top10": [...]}} on facts the source knows and the receiver does not."""
    keys = [k for _, k, _ in ROWS if k]
    out = {k: {"top1": [], "top10": []} for k in keys}
    for f in sorted(glob.glob(str(RESULTS / "main/table1/facts/*.json"))):
        cases = result(f)["cases"]["A_knows_B_not"]
        for k in keys:
            ranks = np.array([c["conds"][k]["rank"] for c in cases if k in c["conds"]])
            out[k]["top1"].append(float((ranks == 1).mean()))
            out[k]["top10"].append(float((ranks <= 10).mean()))
    return out


def photograph_scores():
    """{photographs key: {"top1": [one value per pair], "top10": [...]}} from the stored CLIP ranks."""
    topk = result("main/table1/photographs_topk.json")
    keys = [k for _, _, k in ROWS if k]
    return {k: {m: [topk[p][k][m] for p in sorted(topk)] for m in ("top1", "top10")} for k in keys}


def bootstrap_difference(a, b, n=5000, seed=0):
    """Mean of a - b over pairs, with a 95% interval from resampling pairs."""
    d = np.array(a) - np.array(b)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def numbers():
    """{test: {row: {metric: (mean, standard error)}}} and the paired differences."""
    scores = {"facts": fact_scores(), "photographs": photograph_scores()}
    cells, diffs = {}, {}
    for test, col in (("facts", 1), ("photographs", 2)):
        by_row = {row[0]: scores[test][row[col]] for row in ROWS if row[col]}
        cells[test] = {r: {m: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))) for m, v in s.items()}
                       for r, s in by_row.items()}
        for base in ("Loss-trained stitch", "Token-state ridge"):
            for m in ("top1", "top10"):
                diffs[test, base, m] = bootstrap_difference(by_row[OURS][m], by_row[base][m])
    return dict(cells=cells, differences=diffs)


def latex(n):
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Unknown facts} & \multicolumn{2}{c}{Photographs} \\",
             r" & top-1 & top-10 & top-1 & top-10 \\", r"\midrule"]
    for row, _, _ in ROWS:
        cells = []
        for test in ("facts", "photographs"):
            for m in ("top1", "top10"):
                c = n["cells"][test].get(row, {}).get(m)
                cells.append("--" if c is None else f"{c[0]:.2f} $\\pm$ {c[1]:.2f}")
        name = rf"\textbf{{{row}}}" if row == OURS else row
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    from paper.common import out
    n = numbers()
    text = latex(n)
    print(text)
    print()
    for (test, base, m), (d, lo, hi) in n["differences"].items():
        print(f"{test:12s} {m:6s} TransLatent - {base:24s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    with open(out("table1.tex"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
