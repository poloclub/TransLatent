"""The committed figure data matches what the scripts write from results/."""
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from paper.figure_data import fig2, fig3, fig4


@pytest.mark.parametrize("module", [fig2, fig3, fig4], ids=["fig2", "fig3", "fig4"])
def test_figure_data_is_current(module, tmp_path):
    committed = Path(module.__file__).parent / module.__name__.rsplit(".", 1)[1]
    fresh = module.write(tmp_path)
    names = sorted(p.name for p in committed.glob("*.csv"))
    assert names == sorted(p.name for p in fresh.glob("*.csv"))
    for name in names:
        assert (committed / name).read_text() == (fresh / name).read_text(), f"{name} is out of date: rerun the script"
