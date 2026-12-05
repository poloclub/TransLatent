# Results

The stored results behind every number in the main paper. The figure data and table scripts in `paper/` read only these
files, so the paper can be rebuilt on any machine with no GPU and no models:

```
python -m paper.figure_data.fig2
pytest tests/test_paper_numbers.py
```

Each file was copied from the run that produced it. `MANIFEST.json` lists, for every file, its checksum, where it came
from, the script that wrote it and the command that ran that script.

## What is where

| Folder | Contents |
|---|---|
| `main/fig2/stitch/` | One file per receiving model: its loss on 125 held-out documents for every map from every source |
| `main/fig2/stitch_random_source/` | The same, with sources whose weights are random |
| `main/fig2/stitch_unpaired/` | The same, for the frame fitted with no paired text (`unpaired_fit.json` records the seed choice) |
| `main/fig2/stitch_unpaired_seeds/` | The same, for the other four seeds of that fit |
| `main/fig2/stitch_vecmap/` | The same, for VecMap maps |
| `main/fig2/stitch_ridge_passages/` | The same, with the ridge maps fitted on paired token and passage states |
| `main/fig2/bootstrap.json` | 95% intervals for each row of Fig. 2 from resampling documents |
| `main/table1/facts/` | One file per model pair: every fact tested, with the rank of the true answer under each condition |
| `main/table1/photographs/` | One file per model pair: every description written, under each condition |
| `main/table1/photographs_topk.json` | CLIP retrieval ranks of those descriptions |
| `main/table2/` | Shared feature counts by dictionary size (`sizes.json`), against baselines, over three seeds, and for a held-out model (`attach/`) |
| `main/fig3/` | Feature labels, steering prompts and judge scores (`steering_written_*` for the directions built from written examples), the feature trees, steered samples and the tree's labels |
| `main/fig4/bands*/` | Agreement by span of text for families, fine-tunes, seeds and the other-document floor |
| `main/fig4/neurons*/` | Feature and neuron agreement for families, fine-tunes (also at other sizes) and seeds |
| `main/text_numbers/` | Numbers quoted in the text: the theme-free frame, the variance split, the left-out model, the three fits (`frames/`), the round trip and inverse maps, the geometry of the pairwise maps, and the 14 attached models (`attached_models/`, one folder per model) |
| `appendix/` | One folder per appendix item (so far `fact_fitted_rotation/`, see its README) |

## Keys inside the stitching files

`per_doc_loss` maps a condition to the receiver's loss on each document. `{A}` is the source model.

| Key | Condition |
|---|---|
| `native` | the receiver's own states (recovery 1) |
| `mean` | the receiver's mean state at every position (recovery 0) |
| `tokonly` | the receiver's token table: its mean state for each token over the fitting documents, with no source (floor) |
| `hub_gsqrt:{A}` | TransLatent: the source's states through the frame |
| `ridge:{A}` | a ridge map fitted on paired token states (the ridge row of Fig. 2b and Table 1) |
| `ridgej:{A}` | a ridge map fitted on paired token and passage states (in `stitch_ridge_passages/`, quoted in the text) |
| `trainedu:{A}` | a stitch trained on the receiver's loss |
| `avg_gsqrt:{all}` | the other five models' states averaged in the frame, then written into the receiver (the pooled row of Fig. 2b) |
| `other_gsqrt` | another document's states through the frame |
| `unp:{A}`, `vecmap:{A}` | maps fitted with no paired text |
| `loorcv:{A}`, `loosrc:{A}` | the frame refitted without the receiver or the source, which is then attached |

## Keys inside the fact files

`cases["A_knows_B_not"]` holds facts the source knows and the receiver does not. Each case has `conds[c]["rank"]`,
the rank of the true answer under condition `c`: `own` (the receiver's own states), `A_hub` (TransLatent), `A_ridge`
(ridge map on token states), `A_trained` (loss-trained stitch) and `unrelated_hub` (another prompt's states through the frame).
