"""Unit tests for 3-GPU headless hunter, DriveAppendUploader, teardown guard, and self-driving VM supervisor."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._colab_v3_common import ensure_locked_worker_venv  # noqa: E402
from scripts.colab_v3_a100_stage2 import (  # noqa: E402
    build_g4_stage2_program,
    build_h100_stage2_program,
    build_remote_self_driving_supervisor_script,
    should_stop_runtime_on_exit,
)
from scripts.colab_v3_headless_hunter import (  # noqa: E402
    check_mismatch_fuse,
    classify_hunted_gpu,
    next_backoff_seconds,
    select_hunter_target,
)
from scripts.drive_append_uploader import DriveAppendUploader  # noqa: E402


def test_never_stop_runtime_on_transient_websocket_or_poll_errors():
    for reason in ("ALL_DONE", "BUDGET_DRAIN", "HARDWARE_MISMATCH", "USER_SIGNAL"):
        assert should_stop_runtime_on_exit(reason) is True

    for reason in (None, "WEBSOCKET_ERROR", "PROXY_ERROR", "POLL_ERROR", "NETWORK_ERROR", "PREEMPTED"):
        assert should_stop_runtime_on_exit(reason) is False


@pytest.mark.parametrize(
    ("hw_info", "expected_cls"),
    [
        ({"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "vram_total_mib": 97887.0, "compute_cap_smi": "12.0"}, "G4_BLACKWELL"),
        ({"gpu_name": "NVIDIA H100 80GB HBM3", "vram_total_mib": 81559.0, "compute_cap_smi": "9.0"}, "H100_HOPPER"),
        ({"gpu_name": "NVIDIA A100-SXM4-80GB", "vram_total_mib": 81920.0, "compute_cap_smi": "8.0"}, "A100_80GB"),
        ({"gpu_name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960.0, "compute_cap_smi": "8.0"}, "HARDWARE_MISMATCH"),
        ({"gpu_name": "NVIDIA L4", "vram_total_mib": 23034.0, "compute_cap_smi": "8.9"}, "HARDWARE_MISMATCH"),
        ({"gpu_name": "Tesla T4", "vram_total_mib": 15360.0, "compute_cap_smi": "7.5"}, "HARDWARE_MISMATCH"),
        ({"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "vram_total_mib": 97887.0, "compute_cap_smi": "10.0"}, "HARDWARE_MISMATCH"),
    ],
)
def test_classify_hunted_gpu_routes_g4_h100_a100_80g_and_rejects_40g(hw_info, expected_cls):
    cls, _ = classify_hunted_gpu(hw_info)
    assert cls == expected_cls


def test_two_eligible_gpu_rotation_g4_a100_hm_excludes_ineligible_h100():
    k0, s0, c0 = select_hunter_target(0, "120000")
    k1, s1, c1 = select_hunter_target(1, "120100")
    k2, _, _ = select_hunter_target(2, "120200")
    assert (k0, k1, k2) == ("G4", "A100_HM", "G4")
    assert "--gpu" in c0 and "G4" in c0 and s0 == "hunt-g4-120000"
    assert "--gpu" in c1 and "A100" in c1 and "--high-mem" in c1 and s1 == "hunt-a100-120100"
    for i in range(6):
        assert select_hunter_target(i, "120000")[0] != "H100"


def test_backoff_escalates_300_to_600_with_jitter_and_mismatch_fuse():
    rng = random.Random(42)
    b1 = next_backoff_seconds(1, rng=rng)
    b2 = next_backoff_seconds(2, rng=rng)
    b6 = next_backoff_seconds(6, rng=rng)
    b99 = next_backoff_seconds(99, rng=rng)
    assert 310.0 <= b1 <= 330.0
    assert 370.0 <= b2 <= 390.0
    assert 610.0 <= b6 <= 630.0
    assert 610.0 <= b99 <= 630.0

    assert check_mismatch_fuse(0.0) is False
    assert check_mismatch_fuse(2.0) is False
    assert check_mismatch_fuse(2.01) is True


def test_remote_self_driving_supervisor_compiles_for_all_three_targets():
    shas = {"Qwen/Qwen3.8-27B-FP8": "c" * 40, "Qwen/Qwen3.8-27B": "a" * 40, "nicosuter/Qwen3.8-27B-AWQ": "b" * 40}
    h100_units = build_h100_stage2_program(shas)
    g4_units = build_g4_stage2_program(shas)
    assert h100_units[0].kind == "h100_strict_smoke"
    assert g4_units[0].kind == "g4_strict_smoke"
    assert any(u.kind == "p05_profile_h100" for u in h100_units)
    assert any(u.kind == "p05_profile_g4" for u in g4_units)
    assert any(u.kind == "open_loop" for u in h100_units)
    assert any(u.kind == "hard_eval" for u in g4_units)

    for hw_target, unit in (("G4-Blackwell-96GB", g4_units[0]), ("H100-80GB", h100_units[0])):
        src = build_remote_self_driving_supervisor_script(
            units_plan=[
                {
                    "unit_id": unit.unit_id,
                    "priority": unit.priority,
                    "kind": unit.kind,
                    "model_repo": unit.model_repo,
                    "model_family": unit.model_family,
                    "quant_format": unit.quant_format,
                    "kv_cache_dtype": unit.kv_cache_dtype,
                    "params": unit.params,
                }
            ],
            completed_units=[],
            remote_repo="/content/repo_stage2",
            remote_out="/content/vllm_stage2_out",
            remote_venv="/content/vllm_stage2_venv",
            hf_home="/local-scratch/hf_cache_test",
            hardware_target=hw_target,
        )
        compile(src, f"supervisor_{hw_target}.py", "exec")


def test_drive_append_uploader_immutable_snapshots_and_kopia_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError, match="kopia-repo"):
        DriveAppendUploader("kopia-repo-bad", lexvard_root=tmp_path)
    with pytest.raises(ValueError, match="Invalid run_name"):
        DriveAppendUploader("../escape", lexvard_root=tmp_path)

    uploader = DriveAppendUploader("v3_auto_h100_test", lexvard_root=tmp_path, gdrive_bin="/bin/true")
    local_res = tmp_path / "local_res"
    (local_res / "raw").mkdir(parents=True)
    raw_file = local_res / "raw" / "cell1.jsonl"
    raw_file.write_text('{"ok": true}\n', encoding="utf-8")
    ckpt_file = local_res / "checkpoint_state.json"
    ckpt_file.write_text(json.dumps({"step": 1}), encoding="utf-8")
    budget_file = local_res / "budget_ledger_stage2.json"
    budget_file.write_text(json.dumps({"balance_cu": 140.0}), encoding="utf-8")

    # Step 1 snapshot (no push)
    s1 = uploader.upload_step_snapshot(
        step_index=1,
        step_tag="p0",
        local_results_dir=local_res,
        checkpoint_path=ckpt_file,
        budget_path=budget_file,
        push=False,
    )
    assert (uploader.snapshots_dir / "step_01_p0_checkpoint.json").is_file()
    assert (uploader.snapshots_dir / "step_01_p0_budget.json").is_file()
    assert Path(s1["sha256_manifest"]).is_file()
    assert (uploader.run_dir / "raw" / "cell1.jsonl").is_file()

    # Modifying raw_file MUST NOT overwrite existing file in run_dir; creates timestamped sibling
    raw_file.write_text('{"ok": true, "v": 2}\n', encoding="utf-8")
    uploader.sync_immutable_tree(local_res)
    raw_files = sorted((uploader.run_dir / "raw").glob("cell1*.jsonl"))
    assert len(raw_files) == 2
    assert raw_files[0].read_text(encoding="utf-8") == '{"ok": true}\n'

    # Final package writes FINAL_SHA256SUMS.txt
    extra_rep = tmp_path / "summary.json"
    extra_rep.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        uploader,
        "push_lexvard",
        lambda **kwargs: {"returncode": 0, "stdout_tail": "0 B / 0 B"},
    )
    monkeypatch.setattr(
        uploader,
        "verify_via_ls",
        lambda **kwargs: {"returncode": 0, "found_runs_dir": True, "benchmark_entries": []},
    )
    pkg = uploader.upload_final_package(
        local_results_dir=local_res,
        extra_files={"summary.json": extra_rep},
        verify_ls=True,
    )
    assert Path(pkg["final_sha256_manifest"]).is_file()
    assert (uploader.final_pkg_dir / "summary.json").is_file()


def test_ensure_locked_worker_venv_uses_prefer_binary_and_reuses_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "requirements-worker.txt").write_text("vllm==0.35.0\n", encoding="utf-8")
    (repo_dir / "requirements-worker-lock.txt").write_text("vllm==0.35.0\n", encoding="utf-8")
    venv_dir = tmp_path / "venv"

    cmds: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="0.35.0\n", stderr="")

    monkeypatch.setattr("scripts._colab_v3_common.shutil.which", lambda _: "/usr/local/bin/uv")
    monkeypatch.setattr("scripts._colab_v3_common.subprocess.run", _fake_run)

    ensure_locked_worker_venv(repo_dir, venv_dir)
    pip_cmds = [c for c in cmds if "install" in c and "-r" in c]
    assert len(pip_cmds) == 1
    assert "--prefer-binary" in pip_cmds[0]

    py_bin = venv_dir / "bin" / "python"
    py_bin.parent.mkdir(parents=True)
    py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    cmds.clear()
    ensure_locked_worker_venv(repo_dir, venv_dir)
    assert len(cmds) == 1 and "-c" in cmds[0]
