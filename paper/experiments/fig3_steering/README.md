# Figure 3: steering and the feature tree

(a) Each model is steered along shared dictionary features and the continuations are judged for the concept and for
fluency. (b) A feature of the 128-feature dictionary splits into finer features at 256 and 512, and each model writes
about the highlighted feature when steered along it. Settings are in `paper/config/fig3_steering.yaml`. Results go to
`results/main/fig3/` unless `--out` says otherwise. Every script uses the joint frame, its windows and the dictionaries
of Table 2.

Every script runs as a module from the repository root, for example
`python -m paper.experiments.fig3_steering.judge_steering`.

## The judge

Labels and steering scores come from an LLM judge (gpt-4o-mini). The API key is read from the `OPENAI_API_KEY`
environment variable and is never written anywhere. Every reply is cached. With the released caches, both judging steps
reproduce the paper's numbers with no network access. Rejudging everything from scratch is about 930,000 calls.

The steering prompts are AxBench's concept and fluency templates, copied verbatim into `axbench_prompts.py`.

## Order

| Step | Command | Writes |
|---|---|---|
| 1 | `label_features` | `autointerp_512.json`: a label and a detection score for each shared feature (calls the judge) |
| 2 | `prepare` | the features to steer and every direction for every model, in the steering run folder |
| 3 | `generate MODEL` for each model | the steered continuations (about 85 MB a model) |
| 4 | `judge_steering` | `steering_judge.json` (Fig. 3a) |
| 5 | `tree` | `trees.json`: every feature family across the three sizes |
| 6 | `tree_samples` | `tree_samples.json`: what each model writes when steered along the highlighted features |

The labels are stored in `results/`, and the steering run with its judge cache is released (`translatent fetch
steering`). With it downloaded, start at step 4: the judge then answers from its cache and makes no calls.

The labels on the tree in Fig. 3b and the six example continuations were written by hand. They are in
`results/main/fig3/tree_labels.json`.

## Scripts

| Script | What it does |
|---|---|
| `label_features.py` | labels shared features from their top passages and scores each label by detection |
| `prepare.py` | chooses 50 shared features and builds the steering directions of every method for every model |
| `generate.py` | generates steered continuations for one model |
| `judge_steering.py` | scores them with the judge, choosing each feature's strength on separate openers |
| `axbench_prompts.py` | the judge prompts |
| `tree.py` | finds feature families across dictionary sizes |
| `tree_samples.py` | steers each model along the highlighted feature of one size |
