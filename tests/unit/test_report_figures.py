"""Report exhibits are generated only from hash-verified final aggregates."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
from reporting import figures  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "results/final"


@pytest.mark.skipif(not ROOT.is_dir(), reason="Final aggregates are not present")
def test_build_writes_figures_and_headline_macros(tmp_path) -> None:
    written = {path.name for path in figures.build(ROOT, tmp_path)}
    assert {"numbers.tex", "table_bbq.tex", "fig_bbq_accuracy_change.pdf"} <= written
    macros = (tmp_path / "numbers.tex").read_text(encoding="utf-8")
    assert "\\newcommand{\\numHOneSig}{0}" in macros
    assert "\\newcommand{\\numAccChangeMOne}{\\ensuremath{-}5.47}" in macros
    assert "\\newcommand{\\numExtractTen}{100}" in macros


@pytest.mark.skipif(not ROOT.is_dir(), reason="Final aggregates are not present")
def test_build_refuses_an_aggregate_that_differs_from_its_digest(tmp_path) -> None:
    root = tmp_path / "root"
    shutil.copytree(ROOT, root)
    target = root / "aggregate_results/privacy_h5.json"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(figures.EvidenceError, match="privacy_h5.json"):
        figures.build(root, tmp_path / "out")
