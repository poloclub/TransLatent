"""Data for Figure 2: translation between six models.

Recovery is the share of the receiver's loss that a translated state recovers:
    (loss with the mean state - loss with the translated state) / (loss with the mean state - loss with its own state)
with losses first averaged over the 125 held-out documents.

Writes paper/figure_data/fig2/ (committed, next to this script):
  pairs.csv      every directed pair for every row of panel b: row, label, source, receiver, recovery
  receivers.csv  per row and receiver: the mean, lowest and highest recovery over its five sources
  rows.csv       per row: the mean over all pairs, its 95% interval from resampling documents, and the number of pairs
                 (for the pooled row and the floor, the number of receivers)
  models.csv     panel a: each model's mean TransLatent recovery as a source and as a receiver
  controls.csv   the controls off the scale of panel b: another document's states, sources with random weights

Usage: python -m paper.figure_data.fig2
"""
from pathlib import Path

import numpy as np

from paper.common import NAMES, ORDER, result, write_csv

PAIRS = [(a, b) for b in ORDER for a in ORDER if a != b]   # (source, receiver)

# row id: (label, results folder, key in per_doc_loss, label in bootstrap.json). {A} is the source model.
ROWS = {
    "trained": ("loss-trained stitch (single source)", "stitch", "trainedu:{A}", "loss-trained stitch"),
    "translatent": ("TransLatent (paired text)", "stitch", "hub_gsqrt:{A}", "TransLatent (paired text)"),
    "ridge_tokens": ("ridge regression (paired text, token states)", "stitch", "ridge:{A}", "ridge regression (token states)"),
    "ridge": ("ridge regression (paired text, token + passage states)", "stitch_ridge_passages", "ridgej:{A}",
              "ridge regression (token + passage states)"),
    # the frame and VecMap with no paired text are fitted on token states only
    "translatent_unpaired": ("TransLatent (no paired text, token states)", "stitch_unpaired", "unp:{A}",
                             "TransLatent (no paired text, token states)"),
    "vecmap": ("VecMap (no paired text, token states)", "stitch_vecmap", "vecmap:{A}", "VecMap (no paired text, token states)"),
}
FLOOR = ("token identity: the receiver's mean state for each token, no source", "stitch", "tokonly", "token identity")
# the other five models' states averaged in the frame, then written into the receiver: one value per receiver
POOLED = ("TransLatent (five sources pooled)", "stitch", "avg_gsqrt:", "TransLatent (five sources pooled)")


def recovery(losses, key):
    """Recovery of one map from a receiver's per-document losses."""
    mean, native, mapped = (np.mean(losses[k]) for k in ("mean", "native", key))
    return (mean - mapped) / (mean - native)


def losses(folder, receiver):
    return result(f"main/fig2/{folder}/{receiver}.json")["per_doc_loss"]


def pooled_key(losses, prefix=POOLED[2]):
    """The one condition that averages all five sources. Its name lists them, in the order the run used."""
    keys = [k for k in losses if k.startswith(prefix) and k.count("+") == len(ORDER) - 2]
    assert len(keys) == 1, keys
    return keys[0]


def numbers():
    """Every number Fig. 2 shows, from results/main/fig2/."""
    rows = {r: {(a, b): recovery(losses(folder, b), key.format(A=a)) for a, b in PAIRS} for r, (_, folder, key, _) in ROWS.items()}
    floor = {b: recovery(losses(FLOOR[1], b), FLOOR[2]) for b in ORDER}
    pooled = {b: recovery(l, pooled_key(l)) for b in ORDER for l in [losses(POOLED[1], b)]}
    other_document = {b: recovery(losses("stitch", b), "other_gsqrt") for b in ORDER}
    random_source = []
    for b in ORDER:
        l = losses("stitch_random_source", b)
        random_source += [recovery(l, k) for k in l if k.startswith("hub_gsqrt:")]
    ours = rows["translatent"]
    lowest = min(ours, key=ours.get)
    means = {"pooled": float(np.mean(list(pooled.values())))} | {r: float(np.mean(list(v.values()))) for r, v in rows.items()}
    means["floor"] = float(np.mean(list(floor.values())))
    return dict(rows=rows, pooled=pooled, floor=floor, means=means, lowest_pair=(lowest, ours[lowest]),
                other_document=float(np.mean(list(other_document.values()))), random_source=float(np.mean(random_source)),
                as_source={m: float(np.mean([ours[m, b] for b in ORDER if b != m])) for m in ORDER},
                as_receiver={m: float(np.mean([ours[a, m] for a in ORDER if a != m])) for m in ORDER})


def write(folder=Path(__file__).parent / "fig2"):
    """Write the CSV files of this figure into folder."""
    folder = Path(folder)
    n = numbers()
    labels = {"pooled": POOLED[0]} | {r: v[0] for r, v in ROWS.items()} | {"floor": FLOOR[0]}
    pairs = [(r, labels[r], a, b, v) for r, values in n["rows"].items() for (a, b), v in values.items()]
    write_csv(folder / "pairs.csv", ["row", "label", "source", "receiver", "recovery"], pairs)

    per_receiver = []
    for r, values in n["rows"].items():
        for b in ORDER:
            v = [x for (a, rb), x in values.items() if rb == b]
            per_receiver.append((r, labels[r], b, NAMES[b], float(np.mean(v)), min(v), max(v)))
    per_receiver = [("pooled", labels["pooled"], b, NAMES[b], v, v, v) for b, v in n["pooled"].items()] + per_receiver
    per_receiver += [("floor", labels["floor"], b, NAMES[b], v, v, v) for b, v in n["floor"].items()]
    write_csv(folder / "receivers.csv", ["row", "label", "receiver", "name", "mean", "low", "high"], per_receiver)

    intervals = result("main/fig2/bootstrap.json")
    boot = {"pooled": POOLED[3]} | {r: v[3] for r, v in ROWS.items()} | {"floor": FLOOR[3]}
    write_csv(folder / "rows.csv", ["row", "label", "mean", "interval_low", "interval_high", "pairs"],
              [(r, labels[r], n["means"][r], intervals[boot[r]]["lo"], intervals[boot[r]]["hi"], len(n["rows"].get(r, n["floor"])))
               for r in labels])
    write_csv(folder / "models.csv", ["model", "name", "as_source", "as_receiver"],
              [(m, NAMES[m], n["as_source"][m], n["as_receiver"][m]) for m in ORDER])
    (a, b), v = n["lowest_pair"]
    write_csv(folder / "controls.csv", ["control", "recovery", "interval_low", "interval_high"],
              [("another document's states", n["other_document"], intervals["other document"]["lo"], intervals["other document"]["hi"]),
               ("sources with random weights", n["random_source"], "", ""),
               (f"lowest pair, {NAMES[a]} to {NAMES[b]}", v, "", "")])
    return folder


def main():
    print(f"wrote {write()}")


if __name__ == "__main__":
    main()
