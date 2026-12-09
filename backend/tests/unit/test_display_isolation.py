"""The avatar viewer's standard outfits are display only (2026-12-09).

Garments live in frontend/src/garments/ (rules, generated face lists + edge field, three.js shell builder). These
tests make sure they can never reach a measurement:
- no backend module mentions or imports them;
- the generator writes only the viewer's region file;
- the region file fits Anny's topology (the viewer meshes keep Anny's face order);
- stage 7 on a real fit gives bit-identical measurements with the garment files lying next to the fit (skipped when
  no real fit is on this machine: results/ is never committed).
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
BACKEND_SRC = REPO / "backend" / "src" / "digitaltrack"
GARMENTS = REPO / "frontend" / "src" / "garments"
GENERATOR = REPO / "frontend" / "scripts" / "make_garments.py"


def test_no_backend_module_references_garments():
    hits = [str(p.relative_to(REPO)) for p in BACKEND_SRC.rglob("*.py")
            if re.search(r"garment|outfit|frontend[/\\.]src", p.read_text(encoding="utf-8"), re.I)]
    assert hits == [], f"backend code must not read the viewer's clothing: {hits}"


def test_generator_writes_only_the_viewer_region_file():
    spec = importlib.util.spec_from_file_location("make_garments", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # top level only: main() is not run
    assert mod.GARMENT_DIR == GARMENTS
    src = GENERATOR.read_text(encoding="utf-8")
    writes = re.findall(r"\.(write_text|write_bytes|savez\w*|export|dump)\(", src)
    assert writes == ["write_text"], writes
    assert 'GARMENT_DIR / "anny_garments.json"' in src
    assert not re.search(r"results|scans[/\\]|data[/\\]", src)


def test_region_file_matches_rules_and_anny_topology():
    doc = json.loads((GARMENTS / "anny_garments.json").read_text(encoding="utf-8"))
    rules = json.loads((GARMENTS / "garment_rules.json").read_text(encoding="utf-8"))
    assert doc["rules_version"] == rules["version"], "re-run frontend/scripts/make_garments.py"
    assert doc["outfits"] == rules["outfits"] == {"male": ["tee", "shorts"], "female": ["tank", "shorts"]}
    pytest.importorskip("anny")
    from digitaltrack.bodyscan.fit import load_model
    n_faces = int(load_model().faces.shape[0])
    assert doc["face_count"] == n_faces
    for name, g in doc["garments"].items():
        assert g["faces"] and all(0 <= s <= e < n_faces for s, e in g["faces"]), name
        assert len(g["corners"]) == 3 * sum(e - s + 1 for s, e in g["faces"]), name


def _real_fit() -> Path | None:
    fits = sorted((REPO / "results" / "bodyscan").glob("*/run_*/fit_*/fit_state.npz"))
    fits = [p.parent for p in fits if (p.parent / "fit_log.json").is_file() and (p.parent.parent / "run_log.json").is_file()]
    return fits[-1] if fits else None


def test_measurements_bit_identical_with_viewer_clothing_present(tmp_path):
    pytest.importorskip("anny")
    fit = _real_fit()
    if fit is None:
        pytest.skip("no real fit under results/bodyscan on this machine")
    from digitaltrack.bodyscan.pipeline import measure_fit

    def stage(name: str, clothed: bool) -> Path:  # a copy: results/ is never written by tests
        run = tmp_path / name / fit.parent.name
        dst = run / fit.name
        dst.mkdir(parents=True)
        shutil.copy2(fit.parent / "run_log.json", run / "run_log.json")
        for f in ("fit_state.npz", "fit_log.json"):
            shutil.copy2(fit / f, dst / f)
        if clothed:  # every clothing file beside the fit, where a leak would most likely pick it up
            for f in GARMENTS.iterdir():
                shutil.copy2(f, dst / f.name)
                shutil.copy2(f, run / f.name)
        return dst

    bare, clothed = stage("bare", False), stage("clothed", True)
    m_bare, m_clothed = measure_fit(bare), measure_fit(clothed)
    assert json.dumps(m_bare, sort_keys=True) == json.dumps(m_clothed, sort_keys=True)
    assert (bare / "measurements.json").read_bytes() == (clothed / "measurements.json").read_bytes()
