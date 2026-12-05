"""Data for Figure 4: what the models share and what they keep private.

(a) Agreement of two models' states (cosine), split by how long the content persists in the text, for three kinds of
    pairs and the other-document floor.
(b) For each shared dictionary feature: do two models fire it on the same passages, do the same neurons fire for it, and
    do those neurons write the same direction? Each value is a median over features for one pair of models. The panel
    shows the median of those over pairs of different families, over seed families (each family's own median over its
    pairs of seeds) and over fine-tunes, with their range.

Writes paper/figure_data/fig4/ (committed, next to this script):
  bands.csv         per kind of pair and band: the mean, lowest and highest over its members, and how many there are
  band_members.csv  every member's value: a receiver for families and the floor, a fine-tune, or a seed family
  neurons.csv       panel b: per kind of pair and measure, the median, its lowest and highest member, and what it is taken
                    over
  neuron_chance.csv panel b, the chance mark: the best-match correlation of neurons when one model's passages are
                    shuffled, for families and seeds

Usage: python -m paper.figure_data.fig4
"""
import glob
from pathlib import Path

import numpy as np

from paper.common import ORDER, RESULTS, result, write_csv

BANDS = ["b1", "b2", "b3", "b4", "b5"]
SPANS = {"b1": "<2", "b2": "2-4", "b3": "4-16", "b4": "16-64", "b5": "64+"}       # tokens the content persists over
KINDS = {"families": "different families", "seeds": "two seeds of one model", "finetunes": "a model and its fine-tune",
         "floor": "another document (floor)"}
MEASURES = ["the feature fires on the same passages", "the same neurons fire for it", "those neurons write the same direction"]


def files(pattern):
    return sorted(glob.glob(str(RESULTS / "main/fig4" / pattern)))


def band_rows():
    """{kind: {member: [value per band]}}."""
    return dict(
        families={m: [result(f"main/fig4/bands/{m}.json")["extra"][f"cos:{b}"] for b in BANDS] for m in ORDER},
        seeds={Path(f).stem: [result(f)["mean"][b] for b in BANDS] for f in files("bands_seeds/*.json")},
        finetunes={Path(f).stem: [result(f)["extra"][f"cos:{b}"] for b in BANDS] for f in files("bands_finetunes/*.json")},
        floor={m: [result(f"main/fig4/bands_other_document/{m}.json")["extra"][f"nullcos:{b}"] for b in BANDS] for m in ORDER},
    )


def neurons():
    """{kind: [(median, lowest, highest, what it is over) for feature, fire, write]}."""
    fam, ft = {"fire_abs": [], "write_signed": []}, {"fire_abs": [], "write_signed": []}
    for f in files("neurons/allmatch_*.json") + files("neurons_other_sizes/allmatch_*.json"):
        for partner, r in result(f).items():
            group = fam if partner in ORDER else ft
            for k in group:
                group[k].append(r[k])
    # seeds: each seed family's median over its pairs of seeds, then the median over the five families
    seeds = {"feature": [], "fire_abs": [], "write_signed": []}
    for f in files("neurons_seeds/featcorr_*.json"):
        rows = result(f.replace("featcorr_", "allmatch_"))["rows"]
        seeds["feature"].append(np.median(result(f)["pair_medians"]))
        for k in ("fire_abs", "write_signed"):
            seeds[k].append(np.median([r[k] for r in rows]))
    fam["feature"] = [v["median"] for v in result("main/fig4/feature_agreement_families.json")["pairs"].values()]
    ft["feature"] = [v["median"] for v in result("main/fig4/neurons/featcorr_finetunes.json").values()]
    over = dict(families=("15 pairs", "30 ordered pairs", "30 ordered pairs"), seeds=("5 seed families",) * 3,
                finetunes=("13 fine-tunes",) * 3)
    summary = lambda v, n: (float(np.median(v)), float(np.min(v)), float(np.max(v)), n)
    return {kind: [summary(g[k], over[kind][i]) for i, k in enumerate(("feature", "fire_abs", "write_signed"))]
            for kind, g in (("families", fam), ("seeds", seeds), ("finetunes", ft))}


def neuron_chance():
    """The best-match correlation reached by chance: the same search with one model's passages shuffled.
    Median over the 30 ordered family pairs, and over the five seed families (each the median over its pairs)."""
    fam = [r["fire_abs_null"] for f in files("neurons/allmatch_*.json") for partner, r in result(f).items() if partner in ORDER]
    seeds = [np.median([r["fire_abs_null"] for r in result(f)["rows"]]) for f in files("neurons_seeds/allmatch_*.json")]
    return dict(families=float(np.median(fam)), seeds=float(np.median(seeds)))


def numbers():
    rows = band_rows()
    return dict(bands={k: np.array(list(v.values())).mean(0) for k, v in rows.items()}, band_rows=rows, neurons=neurons(),
                neuron_chance=neuron_chance())


def write(folder=Path(__file__).parent / "fig4"):
    """Write the CSV files of this figure into folder."""
    folder = Path(folder)
    n = numbers()
    bands = []
    for kind, members in n["band_rows"].items():
        arr = np.array(list(members.values()))
        for i, b in enumerate(BANDS):
            bands.append((kind, KINDS[kind], b, SPANS[b], float(arr[:, i].mean()), float(arr[:, i].min()), float(arr[:, i].max()), len(arr)))
    write_csv(folder / "bands.csv", ["kind", "label", "band", "span_tokens", "mean", "low", "high", "members"], bands)
    write_csv(folder / "band_members.csv", ["kind", "member", "band", "span_tokens", "cosine"],
              [(kind, member, b, SPANS[b], v[i]) for kind, members in n["band_rows"].items() for member, v in members.items()
               for i, b in enumerate(BANDS)])
    write_csv(folder / "neurons.csv", ["kind", "label", "measure", "median", "low", "high", "over"],
              [(kind, KINDS[kind], MEASURES[i], *n["neurons"][kind][i]) for kind in ("families", "seeds", "finetunes") for i in range(3)])
    write_csv(folder / "neuron_chance.csv", ["kind", "label", "measure", "chance"],
              [(kind, KINDS[kind], MEASURES[1], v) for kind, v in n["neuron_chance"].items()])
    return folder


def main():
    print(f"wrote {write()}")


if __name__ == "__main__":
    main()
