"""Grafik README dibuat ulang dari laporan JSON (smoke test + CI exact)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = ROOT / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exact_ci_matches_clopper_pearson():
    mod = _load_module()
    lo, hi = mod.exact_ci(140, 140)
    assert hi == 1.0
    assert lo == pytest.approx(0.025 ** (1 / 140), abs=1e-9)  # bentuk tertutup untuk k = n
    lo, hi = mod.exact_ci(134, 140)
    assert (lo, hi) == pytest.approx((0.909053, 0.984112), abs=1e-6)  # nilai scipy beta.ppf


def test_make_figures_writes_pngs(tmp_path):
    paths = _load_module().main(["--out", str(tmp_path)])
    assert [p.name for p in paths] == ["fig_cross_source.png", "fig_locked_test.png",
                                       "fig_shortcut.png"]
    for p in paths:
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert p.stat().st_size > 10_000
