# Figure 4: what is shared and what is private

(a) How well two models' states agree, split by how long the content lasts in the text, for different families (through
the frame), seeds of one model and a model with its fine-tune (no map), above an other-document floor. (b) For shared
dictionary features: whether two models fire them on the same passages, whether the same neurons fire, and whether those
neurons write the same direction. Settings are in `paper/config/fig4_shared_private.yaml`. Results go to
`results/main/fig4/` unless `--out` or `--out-dir` says otherwise.

Every script runs as a module from the repository root, for example
`python -m paper.experiments.fig4_shared_private.bands qwen35-9b`.

## Order

| Step | Command | Writes |
|---|---|---|
| 1 | `bands RECEIVER` for each model | `bands/RECEIVER.json` |
| 2 | `bands RECEIVER --documents 20 --out results/main/fig4/bands_other_document/RECEIVER.json` | the other-document floor |
| 3 | `finetune_bands TAG` for each pair in the config | `bands_finetunes/TAG.json` |
| 4 | `seed_bands FAMILY` for each seed family | `bands_seeds/FAMILY.json` |
| 5 | `extract_states MODEL` (Figure 2) for each other size, then `attach_other_sizes` | the other sizes in the frame |
| 6 | `neurons extract NAME` for every frame model, other size and fine-tune | neuron files (about 8 GB each) |
| 7 | `neurons extract NAME --all` for the same models | `neurons/allmatch_NAME.json`, `neurons_other_sizes/allmatch_NAME.json` |
| 8 | `neurons featcorr` | `neurons/featcorr_finetunes.json`: each fine-tune's agreement with its base on the features |
| 8b | `neurons compare` (appendix) | `neurons/compare.json`: the top neurons matched among the top 300 of the other model |
| 9 | `feature_agreement` (CPU) | `feature_agreement_families.json` |
| 10 | `seed_neurons featcorr FAMILY` and `seed_neurons allmatch FAMILY` | `neurons_seeds/` |

Steps 1 to 4 and 10 need only the models and the Figure 2 artifacts. Steps 6 to 9 need the neuron files, which are
too large to release, so they are rebuilt from the models.


## Scripts

| Script | What it does |
|---|---|
| `bands.py` | agreement by band between models of different families, through the frame |
| `finetune_bands.py` | the same between a model and its fine-tune, with no map |
| `seed_bands.py` | the same between seeds of one architecture |
| `attach_other_sizes.py` | attaches other sizes of the same families to the frame |
| `neurons.py` | the neurons that compute each shared feature, and how they match across models |
| `feature_agreement.py` | how alike two families' activations of the same feature are |
| `seed_neurons.py` | the feature and neuron tests for seeds of one architecture |
