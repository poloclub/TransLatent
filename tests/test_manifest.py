"""Every file under results/ is listed in results/MANIFEST.json and still has the checksum recorded there."""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_results_match_manifest():
    files = json.loads((REPO / "results/MANIFEST.json").read_text())["files"]
    on_disk = {str(p.relative_to(REPO)) for p in (REPO / "results").rglob("*.json") if p.name != "MANIFEST.json"}
    assert on_disk == set(files), sorted(on_disk ^ set(files))[:10]
    for name, entry in files.items():
        assert hashlib.sha256((REPO / name).read_bytes()).hexdigest() == entry["sha256"], name
