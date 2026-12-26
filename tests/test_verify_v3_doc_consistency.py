"""Unit tests for scripts/verify_v3_doc_consistency.py invariants."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify_v3_doc_consistency.py"


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("verify_v3_doc_consistency", VERIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_sha256sums_count_passes_and_catches_stale(tmp_path: Path) -> None:
    mod = _load_verify_module()
    sha_file = tmp_path / "SHA256SUMS"
    sha_file.write_text("a" * 64 + "  file1.json\n" + "b" * 64 + "  file2.json\n", encoding="utf-8")

    ok_docs = {
        "readme": "Verified 2/2 SHA-256 files.",
        "matrix": "Artifact gate: 2/2 SHA-256 OK.",
        "dossier": "2/2 SHA-256 checksums.",
    }
    assert mod.check_sha256sums_count(sha_file, ok_docs) == []

    stale_docs = {
        "readme": "Verified 2/2 SHA-256 files (previously 287/287 SHA-256).",
        "matrix": "Artifact gate: 2/2 SHA-256 OK.",
        "dossier": "Missing exact count here.",
    }
    errs = mod.check_sha256sums_count(sha_file, stale_docs)
    assert any("stale SHA-256 file count 287/287" in e for e in errs)
    assert any("[dossier] missing actual SHA256SUMS count '2/2'" in e for e in errs)


def test_check_no_em_dashes_covers_readme_and_docs(tmp_path: Path) -> None:
    mod = _load_verify_module()
    readme = tmp_path / "README.md"
    doc_ok = tmp_path / "docs" / "clean.md"
    doc_bad = tmp_path / "docs" / "bad.md"
    doc_ok.parent.mkdir(parents=True)

    readme.write_text("Clean README without em-dash.\n", encoding="utf-8")
    doc_ok.write_text("Clean doc - ASCII hyphen and en-dash \u2013 ok.\n", encoding="utf-8")
    doc_bad.write_text("Has forbidden em-dash \u2014 right here.\n", encoding="utf-8")

    assert mod.check_no_em_dashes([readme, doc_ok], repo_root=tmp_path) == []
    errs = mod.check_no_em_dashes([readme, doc_ok, doc_bad], repo_root=tmp_path)
    assert len(errs) == 1
    assert "docs/bad.md" in errs[0]


def test_check_require_live_claims_fails_when_manifest_missing(tmp_path: Path) -> None:
    mod = _load_verify_module()
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    # No claim -> no error
    assert mod.check_require_live_claims({"readme": "Offline audit only."}, results_dir) == []

    # Claims --require-live PASS without v3_execution_manifest.json -> error
    errs = mod.check_require_live_claims(
        {"readme": "Passes bench/audit_v3.py --require-live at rc=0 directly in CI."},
        results_dir,
    )
    assert len(errs) == 1
    assert "v3_execution_manifest.json is missing" in errs[0]
