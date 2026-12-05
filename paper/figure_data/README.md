# Figure data

The paper's figures are drawn by hand. These scripts write everything they show, from `results/` only, as CSV files in
the folders `fig2/`, `fig3/` and `fig4/` here. The files are committed, so there is nothing to run before using them.
`tests/test_figure_data.py` checks that they match what the scripts write. After a change to `results/`, rerun
`paper/run_all.sh` (or one script, for example `python -m paper.figure_data.fig2`) and commit the new files.

| Figure | Panel | File | What it holds |
|---|---|---|---|
| 2 | a | `fig2/models.csv` | each model's mean recovery as a receiver and as a source |
| 2 | b | `fig2/receivers.csv` | per row and receiver: mean, lowest and highest over its sources |
| 2 | b | `fig2/rows.csv` | per row: mean over all pairs (over receivers for the pooled row) and its 95% interval |
| 2 | b | `fig2/controls.csv` | the controls off the scale, and the lowest pair |
| 2 | | `fig2/pairs.csv` | every directed pair for every row |
| 3 | a | `fig3/steering.csv` | per condition and model: harmonic mean, and its range over source models |
| 3 | a | `fig3/steering_means.csv` | per condition: the mean over models |
| 3 | b | `fig3/tree_nodes.csv` | every node: size, feature, label, parent, edge weight, shared, highlighted |
| 3 | b | `fig3/tree_sizes.csv` | per dictionary size: shared features out of those counted |
| 3 | b | `fig3/examples.csv` | the six example continuations and their opener |
| 4 | a | `fig4/bands.csv` | per kind of pair and band: mean, lowest and highest |
| 4 | a | `fig4/band_members.csv` | every member's value |
| 4 | b | `fig4/neurons.csv` | per kind of pair and measure: the median, its lowest and highest member, and what it is over |
| 4 | b | `fig4/neuron_chance.csv` | the chance mark: the same neuron match with one model's passages shuffled |

Model names for labels are in `paper/config/models.yaml` (`name`).
