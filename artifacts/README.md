# Artifacts

Large files that are not kept in git: the fitted frames, cached states, maps, the dictionaries, the steering generations
and the judge caches. They are in the Hugging Face dataset repository `ahalgh/TransLatent`. Download them into this
folder with the package's command line:

```
translatent list                    # every file, by group
translatent fetch frames              # one group
translatent fetch frames/joint.pt     # one file
```

Every file is checked against its sha256 after download. The full list, with sizes and checksums, is
`src/translatent/release.json`. While the repository is private, log in first (`hf auth login`) with an account
that has access.

| Group | Files | Size | Needed for |
|---|---|---|---|
| `frames` | 4 | 3.4 GB | every experiment |
| `states` | 26 | 9.1 GB | Fig. 2, Tables 1 and 2, Fig. 4a |
| `maps` | 90 | 3.9 GB | Fig. 2, Table 1 |
| `passages` | 6 | 14.8 GB | Table 2, Fig. 3 (and the windows, rebuilt from them) |
| `dictionaries` | 13 | 0.9 GB | Table 2, Fig. 3, Fig. 4b |
| `steering` | 15 | 1.2 GB | Fig. 3a (the judge from its cache) |
| `word_states` | 6 | 3.5 GB | Table 1 (photographs) |
| `corpus` | 3 | 0.4 GB | everything that reads text |

## Rebuilt, not downloaded

The passage windows the dictionary is trained on (about 24 GB each) are rebuilt from `passages/` and a frame in under
a minute, and the rebuilt joint windows are identical to the ones the paper used:

```
python -m paper.experiments.fig2_translation.build_windows joint
python -m paper.experiments.fig2_translation.build_windows token
python -m paper.experiments.table2_dictionary.unpaired_windows
```

Not released at all: the per-model neuron files of Fig. 4b (about 8 GB each) and the states each model computed on
its own documents for the fit with no paired text. Both are rebuilt from the models.

The text files under `corpus/` are samples of FineWeb-Edu (ODC-By 1.0). See `docs/data.md`.
