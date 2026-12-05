---
pretty_name: TransLatent
license: other
license_name: mixed
license_link: https://github.com/poloclub/TransLatent/blob/main/LICENSE
tags:
  - interpretability
  - representation-alignment
  - language-models
  - sparse-autoencoders
---

# TransLatent artifacts

The large files behind the paper "TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer
Activations in Language Models" and the `translatent` Python package: the fitted frames, the
cached states, the maps compared against, the shared dictionaries, the steering generations and the judge caches.

The code is at https://github.com/poloclub/TransLatent. With these files, the paper's results can be recomputed without
refitting the frames, maps or dictionaries.

## Download

With the package installed:

```
translatent list                    # every file, by group
translatent fetch frames            # one group, into ./artifacts
translatent fetch frames/joint.pt   # one file
```

Or with `huggingface_hub`:

```python
from huggingface_hub import snapshot_download
snapshot_download("ahalgh/TransLatent", repo_type="dataset", allow_patterns=["frames/*"], local_dir="artifacts")
```

## Contents

The layout is the one the repository's scripts read (`paper/config/data.yaml`).

| Folder | What it holds | Used by |
|---|---|---|
| `frames/` | the token frame, the joint frame of the paper, the joint frame with fourteen more models attached (`all_models.pt`, 20 models), the frame fitted with no paired text, and the joint frame with two random-weight models attached | everything |
| `states/`, `gains/` | each model's token states at its frame block for the 250 shared documents, and the normalization gain of the next block | Figure 2, Tables 1 and 2, Figure 4a |
| `maps/` | the ridge maps on paired tokens alone (`ridge/`, the ridge row of Figure 2 and Table 1) and on tokens and passages (`ridge_passages/`), the stitches trained on the receiver's loss and the VecMap maps, for all 30 directed pairs | Figure 2, Table 1 |
| `passages/` | each model's mean state over 200-character windows of the 14,500 dictionary documents | Table 2, Figure 3 |
| `dictionaries/` | the shared dictionaries from 128 to 8,192 features, the ones fitted with no paired text, and the crosscoder | Table 2, Figures 3 and 4b |
| `steering/`, `judge/` | the steering runs (features, directions, continuations) and the cached judge replies: the main run with the directions for a held-out model (`run/`), and directions built from written examples, in each model (`written/`, with the passages the judge model wrote) and carried from each other model (`written_transfer/`) | Figure 3a and the steering numbers in the text |
| `word_states/` | the state at the last token of each word of the shared documents | Table 1 (photographs) |
| `corpus/` | the FineWeb-Edu samples the models read, and the dictionary documents with the keyword-selected flag | everything that reads text |

Frames load with `translatent.Frame.load`, dictionaries with `translatent.Dictionary.load`.

## Not included

- **The passage windows** (about 24 GB each). They are rebuilt from `passages/` and a frame in under a minute with
  `python -m paper.experiments.fig2_translation.build_windows joint` (and `token`), and
  `python -m paper.experiments.table2_dictionary.unpaired_windows`. The rebuilt joint windows are identical to the ones
  the paper used.
- **The per-model neuron files of Figure 4b** (about 8 GB each). They are rebuilt from the models.
- **Each model's states on its own documents**, for the fit with no paired text. These are rebuilt with
  `python -m paper.experiments.fig2_translation.unpaired extract MODEL`.
- **COCO photographs**, which keep their own licenses. See the data statement in the repository.

## Licenses

The frames, maps, states, dictionaries and generations were made by the authors and are released under the MIT license
of the code. The text under `corpus/` is a sample of FineWeb-Edu (`HuggingFaceFW/fineweb-edu`), under ODC-By 1.0. The
judge caches hold replies from gpt-4o-mini. Each model keeps its own license.

## Content note

The continuations in `steering/` are text written by base models. Continuations that contain words on a fixed list
(sexual terms, self-harm and slurs) are replaced by `[removed N]`, in the continuation files and in the judge prompts,
and a judge reply that repeats such a word keeps only its rating. Every score still reproduces from the cached replies.
The rest is unfiltered, and some of it touches on sensitive topics.

## Citation

The paper reference will be added when it is public.
