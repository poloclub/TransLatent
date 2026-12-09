# TransLatent

[![arXiv](https://img.shields.io/badge/arXiv-2612.09098-red)](https://arxiv.org/abs/2612.09098)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-dataset-yellow)](https://huggingface.co/datasets/ahalgh/TransLatent)
[![PyPI](https://img.shields.io/pypi/v/translatent?color=blue)](https://pypi.org/project/translatent/)
[![License: MIT](https://img.shields.io/badge/License-MIT-success)](https://github.com/poloclub/TransLatent/blob/main/LICENSE)

**A unified coordinate frame for the shared geometry of residual layer activations in language models**

![Six models read the same text. TransLatent aligns their token activations to shared coordinates. A receiver continues from a source model's translated mid-depth states.](https://raw.githubusercontent.com/poloclub/TransLatent/main/docs/figure1.png)

Do independently trained language models learn a common internal representation of language? We examine this in their
residual streams. TransLatent normalizes each model's mid-depth states and fits one orthogonal map per model into a
unified coordinate frame. A state read from one model can be written into any other, and the receiver continues
next-token prediction from it. The frame spans 20 models from 10 families, from 135M to 72B parameters and residual
stream widths of 576 to 8,192.

Motivated by the conclusion of the film [Ghostbusters](https://ghostbusters.fandom.com/wiki/Cross_the_Streams), we start by crossing the residual streams.

## Knowledge transfer

**One map per model supports next-token prediction across all 30 directed pairs.** We discard a receiving model's
entire residual stream up to the mid-depth layers and replace it with a translated source model's state at every
aligned position. On held-out documents this recovers **89.9%** of the next-token loss gap between the mean-state
baseline and the receiver's own states. Pooling five source models raises recovery to **93.5%**, against 92.4% for a
linear stitch trained directly on the loss. Each baseline fits M(M − 1) directed maps. TransLatent fits M. States from
an unrelated document do worse than the mean state, and a randomly initialized source recovers only 7%.

- **There and back again.** Reversing a TransLatent translation recovers the original state up to numerical precision (with equal dimension residual streams).
  Ridge maps and loss-trained stitches keep 48% of the original residual state variance after a round trip.
- **The frame generalizes to held-out models.** Fourteen additional models spanning 135M–72B parameters attach to the
  frozen frame with one map each. They recover 90.7% of the loss gap as sources and 88.6% as receivers.
- **Translation works without paired text.** A frame fitted on documents that no two models read recovers 86.1–86.5%.
  VecMap, the strongest published aligner we evaluated, recovers 82.1%.
- **Factual knowledge transfers.** For facts the receiver does not know, it ranks the source's answer first in 21% of
  cases and in its top ten in 65%.
- **Translation extends across modality.** Text-only models describe photographs they only see through a multimodal
  model's mid-depth states. Their captions pick out the right photograph among 100 in 29% of cases, and place it in
  the top ten in 58%.

## Unified latent dictionaries

**One dictionary identifies features shared by all six models.** We train a single sparse autoencoder on the pooled,
aligned passage states of six models, with no model-specific parameters or agreement term. Of its 507 active features,
**478 (94%)** are shared by all six: their activations on held-out passages correlate at 0.7 or more between every pair
of models. Matching separately trained dictionaries, or training a crosscoder, yields 13% at the same size. The shared
features reflect long-running context: topics (inflation and central banks, sports rules), rhetorical modes
(definitions, safety instructions), stance and document types.

**A new model can use the frozen dictionary through its rotation.** In leave-one-out tests 94.8% of features hold in the
held-out model. Across the 14 additional models the frozen dictionary averages 84.9% feature agreement.

## Model-agnostic steering

**The same feature direction steers all six models.** Written into each model through its rotation, a shared feature
scores **0.58** (the harmonic mean of concept and fluency, judged as in AxBench). Each model's own difference-of-means
direction scores 0.48 and a random direction 0.07. Supervised steering vectors also transfer: directions computed from
written examples in one model reach 97% of the score of directions computed in the receiver.

## Shared representation, private implementation

**Models agree most on persistent context.** After removing the token-identity component, cross-family cosine rises
from 0.41 for content that changes every token to 0.77 for content that persists over more than 64 tokens. Two
independent training runs of the same architecture agree at 0.83.

**Neurons that respond to similar passages write in different directions.** Across families a shared feature's
activations correlate at 0.91. The neurons matched to it correlate at 0.38, and their write directions have a median
cosine of 0.06. Two training runs of the same architecture show the same pattern (0.88, 0.51 and 0.06).

## How it works

Each model gets four components: a mean state μ, a diagonal matrix T of per-coordinate units computed from the model
alone, a scalar n that sets the mean norm of its states to one, and an orthogonal map Q into a shared frame of width
4,096. A state of model A becomes a state of model B as

```math
\hat x_B = \mu_B + \frac{n_B}{n_A}\, T_B^{-1} Q_B Q_A^{\top}\, T_A\, (x_A - \mu_A)
```

The maps come from generalized Procrustes on six core models reading the same text, with positions matched by
character offset across tokenizers. Twelve further sweeps weight token and passage states equally. The language models'
weights never change. [docs/method.md](https://github.com/poloclub/TransLatent/blob/main/docs/method.md) has the details.

This repository has two parts:

- **`translatent`**, a small Python package for residual stream translation, SAE attachment and steering transfer: fit
  a frame, translate states, directions and probes, attach a new model, train and read a shared dictionary.
- **`paper/`**, everything behind the paper's numbers: one script per experiment, the stored results, and the code that
  writes the data behind every figure and table from them.

## Install

```
pip install translatent            # the package
pip install -e ".[paper]"          # in a clone of this repository, to rebuild the paper
```

## Quick start

Translate one model's states into another and let the receiver read them:

```python
import torch
import translatent as tl
from transformers import AutoTokenizer

frame = tl.Frame.load("artifacts/frames/joint.pt")      # translatent fetch frames/joint.pt
a, b = "qwen35-9b", "granite41-8b"
tok_a, tok_b = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B-Base"), AutoTokenizer.from_pretrained("ibm-granite/granite-4.1-8b-base")
model_a = tl.load_lm("Qwen/Qwen3.5-9B-Base", dtype=torch.bfloat16, device_map="cuda")
model_b = tl.load_lm("ibm-granite/granite-4.1-8b-base", dtype=torch.bfloat16, device_map="cuda")

text = "The bridge was closed for repairs, so the bus took the long way round."
ids_a, offsets_a = tl.encode(tok_a, text, use_start=False)
ids_b, offsets_b = tl.encode(tok_b, text, use_start=False)
with tl.capture(model_a, frame.layer(a)) as seen:
    model_a(torch.tensor([ids_a], device="cuda"))

ia, ib = tl.pair_positions(offsets_a, offsets_b)           # line up the two tokenizations
h_b = frame.translate(a, b, seen["states"][0, ia])          # states of A -> states of B
x = torch.tensor([ids_b], device="cuda")
with tl.stitch(model_b, layer=frame.layer(b), states=h_b, positions=ib):
    print(model_b(x, labels=x).loss)
```

### Twenty models

`frames/joint.pt` holds the six models the frame was fitted on. `frames/all_models.pt` (2.8 GB) adds fourteen more,
attached afterwards by one rotation each: SmolLM2 135M, Llama 3.2 1B, SmolLM3 3B, Llama 3.1 8B and its Instruct,
OLMo 3 7B Think, Ministral 3 8B Reasoning, Falcon3 10B, Phi-4, Ministral 3 14B, Mistral Small 3.1 24B, OLMo 3 32B,
Llama 3.1 70B and Qwen2.5 72B. Any of the 20 translates into any other.

```python
frame = tl.Frame.load("artifacts/frames/all_models.pt")     # translatent fetch frames/all_models.pt
info = frame.model_info("llama31-8b")                         # Hugging Face id, revision, block, start token
h_b = tl.average_sources(frame, {a: h_a, c: h_c}, b)          # several sources pooled into one state of B
v_b = frame.translate_direction(a, b, v_a)                    # a steering vector or difference of means
u = frame.read_direction(a, v_a)                              # the same direction in frame coordinates, for any model
w_b, c_b = frame.translate_probe(a, b, w_a, c_a)              # a linear probe: same scores on translated states
```

`translatent info artifacts/frames/all_models.pt` lists every model with its block and Hugging Face id.

To add a model of your own to a frame, see [docs/add_a_model.md](https://github.com/poloclub/TransLatent/blob/main/docs/add_a_model.md).
[notebooks/add_a_model.ipynb](https://github.com/poloclub/TransLatent/blob/main/notebooks/add_a_model.ipynb) does this for
GLM-4 9B, a model the paper did not use, and then uses it with each part of the package.

[notebooks/walkthrough.ipynb](https://github.com/poloclub/TransLatent/blob/main/notebooks/walkthrough.ipynb) runs the paper's main experiments again on two of its
models, Qwen3.5 9B and Granite 4.1 8B, with the baselines, on one GPU.

## Contributing

You can add a model, a steering vector or a dictionary of features. Once in the frame, each one works with every model
there. [docs/contributing.md](https://github.com/poloclub/TransLatent/blob/main/docs/contributing.md) says what to
send. Then open an issue with the matching template.

## The paper

The stored results behind every number of the main paper are in `results/`. From them, on a CPU in seconds:

```
paper/run_all.sh                     # every table, and the data behind every figure
pytest tests/test_paper_numbers.py   # checks every number in the main text
```

The figures are drawn by hand from the CSV files in `paper/figure_data/`, which are committed and kept current by the
tests. The tables go to `out/` as LaTeX.

| Item | What it shows | Numbers from `results/` | Scripts that compute the results |
|---|---|---|---|
| Figure 2 | another model's states, translated, recover most of the receiver's loss | `python -m paper.figure_data.fig2` | [fig2_translation](https://github.com/poloclub/TransLatent/tree/main/paper/experiments/fig2_translation/) |
| Table 1 | facts and photographs carried from one model to another | `python -m paper.tables.table1` | [table1_meaning](https://github.com/poloclub/TransLatent/tree/main/paper/experiments/table1_meaning/) |
| Table 2 | almost every feature of one dictionary is shared by all six models | `python -m paper.tables.table2` | [table2_dictionary](https://github.com/poloclub/TransLatent/tree/main/paper/experiments/table2_dictionary/) |
| Figure 3 | one feature steers every model, and features refine across dictionary sizes | `python -m paper.figure_data.fig3` | [fig3_steering](https://github.com/poloclub/TransLatent/tree/main/paper/experiments/fig3_steering/) |
| Figure 4 | slow content is shared most, and shared features run on different neurons | `python -m paper.figure_data.fig4` | [fig4_shared_private](https://github.com/poloclub/TransLatent/tree/main/paper/experiments/fig4_shared_private/) |
| In the text | the 14 attached models, the round trip and inverse maps, the three fits, the held-out model, the theme-free frame, intervals | `python -m paper.tables.text_numbers` | the folders above |
| Appendix A2.2.7 | a rotation fitted to facts (the Plato's Key report) against TransLatent | `python -m paper.tables.fact_fitted_rotation` | [fact_fitted_rotation](https://github.com/poloclub/TransLatent/tree/main/paper/experiments/appendix/fact_fitted_rotation/) |

The frames, cached states, maps and dictionaries are released (`translatent fetch`). [docs/reproduce.md](https://github.com/poloclub/TransLatent/blob/main/docs/reproduce.md)
has the full guide and the checks run on the ported code.

## Layout

| Folder | What is in it |
|---|---|
| `src/translatent/` | the package |
| `paper/config/` | the models, the data layout and the settings of every experiment |
| `paper/experiments/` | one folder per paper item, and `appendix/` for the appendix items |
| `paper/figure_data/`, `paper/tables/` | the data behind each figure (committed CSV files) and the tables, from `results/` only |
| `results/` | the stored results, with `MANIFEST.json` giving each file's source, script and checksum |
| `artifacts/` | large files, downloaded with `translatent fetch` and not kept in git |
| `notebooks/` | a walkthrough of the main results on two models, and adding a new model |
| `tests/` | package tests and the test of every paper number |
| `docs/` | the method, the reproduction guide, adding a model, contributing, the data statement |

## Citation

Led by [Alex Greenhalgh](https://ahalgh.github.io/), TransLatent was created by [Alex Greenhalgh](https://ahalgh.github.io/), [Mansi Phute](https://mphute.github.io/), [Aeree Cho](https://aereeeee.github.io), [Matthew Hull](https://matthewdhull.github.io), [Alec Helbling](https://alechelbling.com/), [ShengYun Peng](https://shengyun-peng.github.io/), and [Duen Horng Chau](https://poloclub.github.io/polochau/).

For more details, read our [paper on arXiv](https://arxiv.org/abs/2612.09098).

```bibtex
@misc{greenhalgh2026translatentunifiedcoordinateframe,
      title={TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models},
      author={Alexander D. Greenhalgh and Mansi Phute and Aeree Cho and Matthew Hull and Alec Helbling and ShengYun Peng and Duen Horng Chau},
      year={2026},
      eprint={2612.09098},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.09098},
}
```

## License

MIT. The steering judge prompts in `paper/experiments/fig3_steering/axbench_prompts.py` come from AxBench and keep its
license. The VecMap baseline calls a separate clone of VecMap, which is GPL-3.0 and is not included.
