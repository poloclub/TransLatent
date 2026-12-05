"""Table 2: how many dictionary features all six models share.

A feature counts as shared when its activations in every model agree with its activations in the others (the
weakest model's correlation is at least 0.7) on held-out passages. Four ways of building the dictionary:
  Matched                         one dictionary per model, features matched across models afterwards
  Crosscoder                      one dictionary trained on all six models' states at once, with no frame
  TransLatent (no paired text)    one dictionary in the frame fitted without paired text
  TransLatent                     one dictionary in the frame
Each cell is the percentage of counted features that are shared, mean and standard deviation over three seeds.
The last column is the fraction of variance explained (FVE) at 512 features.

Usage: python -m paper.tables.table2
"""
import numpy as np

from paper.common import result

SIZES = ["128", "256", "512", "1024"]
ROWS = [("Matched", "permodel"), ("Crosscoder", "crosscoder"),
        ("TransLatent (no paired text)", "unpaired"), ("TransLatent", "ours")]


def numbers():
    seeds = result("main/table2/seeds.json")
    share = {row: {s: (100 * float(np.mean(seeds[s][key]["share"])), 100 * float(np.std(seeds[s][key]["share"], ddof=1)))
                   for s in SIZES} for row, key in ROWS}
    fve = {row: (float(np.mean(seeds["512"][key]["fve"])), float(np.std(seeds["512"][key]["fve"], ddof=1))) for row, key in ROWS}
    single = result("main/table2/sizes.json")
    single_run = {s: (single[s]["shared"], single[s]["counted"]) for s in SIZES}
    return dict(share=share, fve=fve, single_run=single_run)


def latex(n):
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{Shared by all six (\%)} & FVE \\",
             " & " + " & ".join(f"{int(s):,}" for s in SIZES) + r" & at 512 \\", r"\midrule"]
    for row, _ in ROWS:
        cells = [f"{m:.0f} $\\pm$ {sd:.1f}" for m, sd in (n["share"][row][s] for s in SIZES)]
        name = rf"\textbf{{{row}}}" if row == "TransLatent" else row
        lines.append(f"{name} & " + " & ".join(cells) + f" & {n['fve'][row][0]:.2f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    from paper.common import out
    n = numbers()
    text = latex(n)
    print(text)
    print()
    print("TransLatent, single run: " + ", ".join(f"{a}/{b:,}" for a, b in n["single_run"].values()))
    with open(out("table2.tex"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
