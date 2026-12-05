"""Data for Figure 3: steering through the shared dictionary, and the feature tree.

(a) Each model is steered along one direction for each of 50 random shared features. A judge scores every continuation
    for the concept and for fluency (each 0 to 2), and each value here is their harmonic mean, averaged over features.
    The written-example rows use a direction built from passages the judge model wrote about each feature's label, in
    the model itself or carried over from each of the other five.
(b) Dictionaries of three sizes trained in one frame: a feature at 128 splits into finer features at 256 and 512.

Writes paper/figure_data/fig3/ (committed, next to this script):
  steering.csv        per condition and steered model: harmonic mean, and its lowest and highest over the five source
                      models for directions carried from another model (otherwise the same value)
  steering_means.csv  per condition: the mean over the six models
The text also quotes the held-out model (steered with a dictionary and frame fitted without it) and two ratios, the
shared feature over the model's own difference of means and the transferred written-example direction over the
model's own. numbers() gives each ratio both as a ratio of means and as a mean of per-model ratios.
  tree_nodes.csv      every node of the tree: size, feature, label, parent, correlation with the parent, whether all six
                      models share it, whether it is on the highlighted path
  tree_sizes.csv      per dictionary size: features shared by all six models, out of those counted
  examples.csv        what each model writes when steered along the highlighted feature of one size

Usage: python -m paper.figure_data.fig3
"""
from pathlib import Path

import numpy as np

from paper.common import NAMES, ORDER, result, write_csv

# condition id: (label, group in the figure, judge file in results/main/fig3/, condition in that file)
CONDITIONS = {
    "written": ("written examples: the model's own direction", "written examples", "steering_written_judge.json", "dmw"),
    "written_tl": ("written examples: TransLatent (transferred)", "written examples", "steering_written_transfer_judge.json", "tldm"),
    "prompt": ("concept named in the prompt", "prompt", "steering_judge.json", "prompt"),
    "tl": ("TransLatent", "shared feature", "steering_judge.json", "tl"),
    "cc": ("crosscoder", "shared feature", "steering_judge.json", "cc"),
    "tldm": ("TransLatent (transferred)", "passage direction", "steering_judge.json", "tldm"),
    "lin": ("fitted linear map (transferred)", "passage direction", "steering_judge.json", "lin"),
    "dm": ("the model's own difference of means", "passage direction", "steering_judge.json", "dm"),
    "rnd": ("random direction", "floor", "steering_judge.json", "rnd"),
    # in the text only: each model steered with a frame and dictionary fitted without it
    "held_out": ("held-out model: TransLatent", "held-out model", "steering_judge.json", "ho"),
    "held_out_own": ("held-out model: its own difference of means", "held-out model", "steering_judge.json", "hodm"),
}
IN_FIGURE = [c for c in CONDITIONS if not c.startswith("held_out")]


def steering():
    """{condition: {model: (harmonic mean, lowest over source models, highest over source models)}}."""
    files = {f: result(f"main/fig3/{f}")["models"] for f in {v[2] for v in CONDITIONS.values()}}
    out_ = {}
    for c, (_, _, f, key) in CONDITIONS.items():
        out_[c] = {}
        for m in ORDER:
            e = files[f][m][key]
            per_source = list(e.get("per_source", {}).values()) or [e["harmonic"]]
            out_[c][m] = (e["harmonic"], min(per_source), max(per_source))
    return out_


def ratio(s, top, bottom):
    """top over bottom, as a ratio of the six-model means and as the mean of the six per-model ratios."""
    t, b = (np.array([s[c][m][0] for m in ORDER]) for c in (top, bottom))
    return dict(ratio_of_means=float(t.mean() / b.mean()), mean_of_ratios=float((t / b).mean()))


def paired_difference(top="tl", bottom="dm", resamples=10000, seed=0):
    """Mean of top minus bottom over the 300 (model, feature) cells, with a 95% interval from resampling the cells."""
    j = result("main/fig3/steering_judge.json")["models"]
    d = np.array([a[2] - b[2] for m in ORDER for a, b in zip(j[m][top]["per_feature"], j[m][bottom]["per_feature"])])
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(resamples)]
    return dict(mean=float(d.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)), cells=len(d))


def numbers():
    s = steering()
    return dict(steering=s, means={c: float(np.mean([v[0] for v in s[c].values()])) for c in CONDITIONS},
                ratios=dict(shared_over_own=ratio(s, "tl", "dm"), written_transferred_over_own=ratio(s, "written_tl", "written"),
                            held_out=ratio(s, "held_out", "held_out_own")),
                shared_minus_own=paired_difference())


def tree():
    """Nodes of the tree of the labelled root, with labels and the highlighted path."""
    labels = result("main/fig3/tree_labels.json")
    root = labels["root"]["feature"]
    t = next(t for t in result("main/fig3/trees.json") if t["root"]["feature"] == root)
    path = {tuple(p) for p in labels["highlighted_path"]}
    name = {(128, root): labels["root"]["label"]}
    for c in labels["children"]:
        name[256, c["feature"]] = c["label"]
        for g in c["children"]:
            name[512, g["feature"]] = g["label"]
    r = t["root"]
    nodes = [(128, root, name[128, root], "", "", r["shared"], (128, root) in path)]
    for c in t["kids"]:
        nodes.append((256, c["feature"], name[256, c["feature"]], root, c["edge"], c["shared"], (256, c["feature"]) in path))
        for g in c["kids"]:
            nodes.append((512, g["feature"], name[512, g["feature"]], c["feature"], g["edge"], g["shared"],
                          (512, g["feature"]) in path and (256, c["feature"]) in path))
    return nodes, labels


def write(folder=Path(__file__).parent / "fig3"):
    """Write the CSV files of this figure into folder."""
    folder = Path(folder)
    n = numbers()
    write_csv(folder / "steering.csv", ["condition", "label", "group", "model", "name", "harmonic", "low", "high"],
              [(c, *CONDITIONS[c][:2], m, NAMES[m], *n["steering"][c][m]) for c in IN_FIGURE for m in ORDER])
    write_csv(folder / "steering_means.csv", ["condition", "label", "group", "mean"],
              [(c, *CONDITIONS[c][:2], n["means"][c]) for c in IN_FIGURE])

    nodes, labels = tree()
    write_csv(folder / "tree_nodes.csv", ["size", "feature", "label", "parent", "parent_correlation", "shared", "highlighted"], nodes)
    sizes = result("main/table2/sizes.json")
    write_csv(folder / "tree_sizes.csv", ["size", "shared", "counted"], [(s, sizes[str(s)]["shared"], sizes[str(s)]["counted"]) for s in (128, 256, 512)])
    samples = result("main/fig3/tree_samples.json")
    write_csv(folder / "examples.csv", ["model", "name", "size", "feature", "opener", "continuation"],
              [(m, NAMES[m], samples["out"][m]["size"], dict(map(tuple, labels["highlighted_path"]))[samples["out"][m]["size"]],
                samples["opener"], text) for m, text in labels["examples"].items()])
    return folder


def main():
    print(f"wrote {write()}")


if __name__ == "__main__":
    main()
