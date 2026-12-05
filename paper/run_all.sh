#!/usr/bin/env bash
# Rebuild the data behind the paper's figures, and its tables, from the stored results in results/ (CPU, seconds).
#
# Figure data (CSV) goes to paper/figure_data/fig2, fig3 and fig4. Tables (LaTeX) go to out/.
# To recompute the stored results themselves, see docs/reproduce.md.
set -euo pipefail
cd "$(dirname "$0")/.."

for item in figure_data.fig2 tables.table1 tables.table2 figure_data.fig3 figure_data.fig4 tables.text_numbers; do
    echo "== $item"
    python -m "paper.$item"
done

# appendix tables (markdown)
mkdir -p out
echo "== tables.fact_fitted_rotation"
python -m paper.tables.fact_fitted_rotation > out/fact_fitted_rotation.md
