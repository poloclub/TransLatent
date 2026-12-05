#!/usr/bin/env bash
# Every step of the comparison with a rotation fitted to facts, in order, on one GPU (about ten hours).
# Usage: paper/experiments/appendix/fact_fitted_rotation/run.sh GPU
# Results go to results/appendix/fact_fitted_rotation/, keys and document states to the data folder.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export CUDA_VISIBLE_DEVICES=${1:?usage: run.sh GPU}
m=paper.experiments.appendix.fact_fitted_rotation
six="qwen35-9b granite41-8b olmo3-7b ministral3-8b apertus-8b gemma4-12b"
others() { for a in $six; do [ "$a" != "$1" ] && printf "%s " "$a"; done; }

for model in llama31-8b gemma2-9b; do python -m $m.pilot $model; done
for model in $six llama31-8b gemma2-9b falcon3-7b qwen25-7b qwen25-1.5b; do python -m $m.extract $model --documents; done

# the report's seven pairs, by receiver
python -m $m.pairs llama31-8b gemma2-9b --mode report
python -m $m.pairs falcon3-7b llama31-8b --mode report
python -m $m.pairs gemma2-9b llama31-8b --mode report
python -m $m.pairs qwen25-7b llama31-8b gemma2-9b qwen25-1.5b --mode report
python -m $m.pairs qwen25-1.5b qwen25-7b --mode report

# our 30 pairs
for b in $six; do python -m $m.pairs $b $(others $b) --mode six --grid; done
python -m $m.frames
for b in $six; do python -m $m.frame_swap $b; done
python -m paper.tables.fact_fitted_rotation
