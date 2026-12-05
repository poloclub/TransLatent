# Table 2: the shared dictionary

How many features of one dictionary, trained on all six models' passage states in the frame, every model shares.
Settings are in `paper/config/table2_dictionary.yaml`. Results go to `results/main/table2/` unless `--out` says otherwise.
The passage windows come from `paper/experiments/fig2_translation/build_windows.py`.

Every script runs as a module from the repository root, for example
`python -m paper.experiments.table2_dictionary.heldout`.

## Order

These steps start from the joint frame and its windows (Figure 2, steps 1 to 4).

| Step | Command | Writes |
|---|---|---|
| 1 | `train` | the dictionaries in the joint frame, every size |
| 2 | `unpaired_windows`, then `train --frame unpaired 256 512 1024 2048 4096` | the windows and dictionaries with no paired text |
| 3 | `heldout` | `sizes.json`: shared features by size (seconds) |
| 4 | `baselines` | `baselines.json`: one dictionary per model, matched afterwards, and a crosscoder |
| 5 | `heldout --frame unpaired`, `baselines --frame unpaired` | the same for the frame with no paired text |
| 6 | `seeds` | `seeds.json`: every row retrained with three seeds (the numbers in Table 2) |
| 7 | `attach_model MODEL` for each model | `attach/MODEL.json`: a model held out of frame and dictionary |

The frames, token states, passage states and dictionaries are released (`translatent fetch frames states passages
dictionaries`). With them downloaded, rebuild the windows (`build_windows joint` from Figure 2, and `unpaired_windows`)
and start at step 3.

## Scripts

| Script | What it does |
|---|---|
| `train.py` | one TopK dictionary on the six models' passage states pooled |
| `heldout.py` | features counted, shared and explained on held-out documents |
| `baselines.py` | Matched (one dictionary per model) and Crosscoder |
| `seeds.py` | three seeds of every row, and how often a feature comes back |
| `unpaired_windows.py` | the windows in the frame fitted with no paired text |
| `attach_model.py` | a model held out of frame and dictionary, attached by one rotation |
