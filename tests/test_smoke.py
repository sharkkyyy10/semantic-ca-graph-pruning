import json
from pathlib import Path

from scagp import bench
from scagp.tokens import tokens


def test_tokens_rounds_up() -> None:
    assert tokens("") == 0
    assert tokens("abcd") == 1
    assert tokens("abcde") == 2


def test_quick_bench_writes_valid_shape(tmp_path: Path) -> None:
    out = tmp_path / "mbb.json"
    bench.run(quick=True, out=out, command="test")
    doc = json.loads(out.read_text())
    assert doc["protocol"] == "semantic-ca-graph-pruning"
    assert len(doc["runs"]) >= 2
    for run in doc["runs"]:
        budgets = [p["budget"] for p in run["points"]]
        assert budgets == sorted(budgets)
