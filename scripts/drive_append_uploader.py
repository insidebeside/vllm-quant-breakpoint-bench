#!/usr/bin/env python3
"""Append-only Google Drive sink helper backed by host-sanctioned `gdrive` wrapper.

Design invariants:
- Uses ONLY sanctioned `gdrive` wrapper (`rclone copy --ignore-existing --drive-use-trash=true`).
- Writes ONLY under `<drive_namespace>/runs/<run_name>/`.
- NEVER touches `kopia-repo` or non-project directories, NEVER overwrites historical V1/V2 directories, NEVER bypasses access controls.
- Mutable tracking files (`checkpoint_state.json`, `budget_ledger.json`, `hunter_state.json`, live logs)
  are always staged as immutable step-stamped snapshots under `snapshots/step_NN_<tag>_*.{json,log,sha256}`
  so `--ignore-existing` uploads every incremental milestone cleanly without skipping updated state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from bench.schemas import utc_now_iso

DEFAULT_DRIVE_NAMESPACE = os.environ.get("BENCH_DRIVE_NAMESPACE", "LEXVARD")
DEFAULT_LEXVARD_ROOT = Path(
    os.environ.get("BENCH_DRIVE_STAGE_ROOT", str(Path.home() / "work" / DEFAULT_DRIVE_NAMESPACE))
)
DEFAULT_RUNS_REL = Path(
    os.environ.get("BENCH_DRIVE_RUNS_REL", "benchmarks/vllm-quant-breakpoint-bench/runs")
)
DEFAULT_GDRIVE_BIN = os.environ.get("BENCH_GDRIVE_BIN", str(Path.home() / "bin" / "gdrive"))

_PUSH_LOCK = threading.Lock()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_slug(text: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip())
    return cleaned[:48] or "step"


class DriveAppendUploader:
    """Append-only, step-stamped uploader into `<drive_namespace>/runs/<run_name>/`."""

    def __init__(
        self,
        run_name: str,
        *,
        lexvard_root: Path = DEFAULT_LEXVARD_ROOT,
        gdrive_bin: str = DEFAULT_GDRIVE_BIN,
    ) -> None:
        if ".." in run_name or "/" in run_name or "\\" in run_name or not run_name.strip():
            raise ValueError(f"Invalid run_name: {run_name!r}")
        if "kopia-repo" in run_name.lower():
            raise ValueError("Refusing any path referencing kopia-repo")
        self.run_name = run_name.strip()
        self.lexvard_root = lexvard_root
        self.gdrive_bin = gdrive_bin
        self.run_dir = self.lexvard_root / DEFAULT_RUNS_REL / self.run_name
        self.snapshots_dir = self.run_dir / "snapshots"
        self.final_pkg_dir = self.run_dir / "final_package"
        self.drive_rel_prefix = (Path("LEXVARD") / DEFAULT_RUNS_REL / self.run_name).as_posix()

    def _copy_append_only(self, src: Path, dst: Path) -> Path | None:
        """Copy `src` to `dst` without ever overwriting an existing different file."""
        if not src.is_file():
            return None
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            return dst
        if sha256_file(src) == sha256_file(dst):
            return None  # Identical content already staged
        # Never overwrite existing file: write immutable UTC-timestamped sibling
        ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        alt = dst.with_name(f"{dst.stem}_{ts_tag}{dst.suffix}")
        tmp = alt.with_name(f".{alt.name}.tmp.{os.getpid()}")
        shutil.copy2(src, tmp)
        os.replace(tmp, alt)
        return alt

    def push_lexvard(self, *, dry_run: bool = False, async_push: bool = False, timeout_sec: float = 360.0) -> dict[str, Any]:
        """Run whitelisted `gdrive push LEXVARD [--dry-run]` serialized by lock."""
        cmd = [self.gdrive_bin, "push", "LEXVARD"]
        if dry_run:
            cmd.append("--dry-run")

        def _exec() -> dict[str, Any]:
            with _PUSH_LOCK:
                t0 = time.monotonic()
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
                return {
                    "cmd": cmd,
                    "returncode": proc.returncode,
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                    "stdout_tail": (proc.stdout or "")[-1200:],
                    "stderr_tail": (proc.stderr or "")[-600:],
                }

        if async_push and not dry_run:
            threading.Thread(target=_exec, name=f"gdrive-push-{self.run_name}", daemon=True).start()
            return {"cmd": cmd, "async_started": True, "returncode": 0}
        return _exec()

    def verify_via_ls(self, *, timeout_sec: float = 180.0) -> dict[str, Any]:
        """Verify our benchmark namespace appears in `gdrive ls LEXVARD` (depth 3) without printing kopia-repo."""
        cmd = [self.gdrive_bin, "ls", "LEXVARD"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
        safe_lines = [
            ln.strip()
            for ln in (proc.stdout or "").splitlines()
            if ln.strip() and "kopia-repo" not in ln.lower() and "benchmarks" in ln
        ]
        expected_prefix = DEFAULT_RUNS_REL.as_posix() + "/"
        found_runs_dir = any(
            expected_prefix in ln or ln.endswith("benchmarks/vllm-quant-breakpoint-bench/runs/")
            for ln in safe_lines
        )
        return {
            "returncode": proc.returncode,
            "found_runs_dir": found_runs_dir,
            "benchmark_entries": safe_lines[:50],
        }

    def sync_immutable_tree(self, local_dir: Path, *, exclude_mutable_names: set[str] | None = None) -> list[Path]:
        """Stage all new immutable artifacts (raw JSONL, profiles, manifests, logs, hard_eval, open_loop)."""
        excl = exclude_mutable_names or {
            "checkpoint_state.json",
            "budget_ledger_stage2.json",
            "hunter_state.json",
            "SHA256SUMS",
            "vm_supervisor_state.json",
        }
        staged: list[Path] = []
        if not local_dir.is_dir():
            return staged
        for p in sorted(local_dir.rglob("*")):
            if not p.is_file() or p.name.startswith(".") or p.name in excl:
                continue
            rel = p.relative_to(local_dir)
            copied = self._copy_append_only(p, self.run_dir / rel)
            if copied is not None:
                staged.append(copied)
        return staged

    def upload_step_snapshot(
        self,
        *,
        step_index: int,
        step_tag: str,
        local_results_dir: Path | None = None,
        checkpoint_path: Path | None = None,
        budget_path: Path | None = None,
        hunter_state_path: Path | None = None,
        log_path: Path | None = None,
        push: bool = True,
        async_push: bool = False,
    ) -> dict[str, Any]:
        """Stage immutable artifacts + step-stamped snapshots for mutable trackers + step SHA-256 manifest."""
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        slug = _safe_slug(step_tag)
        prefix = f"step_{step_index:02d}_{slug}"

        staged_files: list[Path] = []
        if local_results_dir is not None:
            staged_files.extend(self.sync_immutable_tree(local_results_dir))

        mapping: list[tuple[Path | None, str]] = [
            (checkpoint_path, f"{prefix}_checkpoint.json"),
            (budget_path, f"{prefix}_budget.json"),
            (hunter_state_path, f"{prefix}_hunter_state.json"),
            (log_path, f"{prefix}.log"),
        ]
        for src, dst_name in mapping:
            if src is not None and src.is_file():
                copied = self._copy_append_only(src, self.snapshots_dir / dst_name)
                if copied is not None:
                    staged_files.append(copied)

        # Write step-stamped SHA-256 manifest covering all newly staged files
        sha_lines = [
            f"{sha256_file(p)}  {p.relative_to(self.run_dir).as_posix()}"
            for p in sorted(staged_files)
            if p.is_file()
        ]
        sha_path = self.snapshots_dir / f"{prefix}.sha256"
        if sha_path.exists():
            ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            sha_path = self.snapshots_dir / f"{prefix}_{ts_tag}.sha256"
        sha_path.write_text("\n".join(sha_lines) + ("\n" if sha_lines else ""), encoding="utf-8")
        staged_files.append(sha_path)

        push_res = self.push_lexvard(async_push=async_push) if push else {"skipped": True}
        return {
            "step_prefix": prefix,
            "run_dir": str(self.run_dir),
            "drive_prefix": self.drive_rel_prefix,
            "staged_count": len(staged_files),
            "sha256_manifest": str(sha_path),
            "push": push_res,
        }

    def upload_final_package(
        self,
        *,
        local_results_dir: Path,
        extra_files: dict[str, Path] | None = None,
        extra_dirs: dict[str, Path] | None = None,
        verify_ls: bool = True,
    ) -> dict[str, Any]:
        """Stage full final analysis package (reports, figures, issue draft, manifests, SHA256SUMS) & push blocking."""
        self.final_pkg_dir.mkdir(parents=True, exist_ok=True)
        staged: list[Path] = []
        staged.extend(self.sync_immutable_tree(local_results_dir))

        for rel_name, src in (extra_files or {}).items():
            if src.is_file():
                c = self._copy_append_only(src, self.final_pkg_dir / rel_name)
                if c is not None:
                    staged.append(c)
        for rel_dir, src_dir in (extra_dirs or {}).items():
            if src_dir.is_dir():
                for f in sorted(src_dir.rglob("*")):
                    if f.is_file() and not f.name.startswith("."):
                        c = self._copy_append_only(f, self.final_pkg_dir / rel_dir / f.relative_to(src_dir))
                        if c is not None:
                            staged.append(c)

        # Final immutable SHA256SUMS covering entire run_dir
        all_files = [
            p for p in sorted(self.run_dir.rglob("*"))
            if p.is_file() and not p.name.startswith(".") and p.name != "FINAL_SHA256SUMS.txt"
        ]
        sha_lines = [f"{sha256_file(p)}  {p.relative_to(self.run_dir).as_posix()}" for p in all_files]
        final_sha_path = self.final_pkg_dir / "FINAL_SHA256SUMS.txt"
        if final_sha_path.exists():
            ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            final_sha_path = self.final_pkg_dir / f"FINAL_SHA256SUMS_{ts_tag}.txt"
        final_sha_path.write_text("\n".join(sha_lines) + ("\n" if sha_lines else ""), encoding="utf-8")

        push_res = self.push_lexvard(dry_run=False, async_push=False)
        dry_check = self.push_lexvard(dry_run=True)
        ls_res = self.verify_via_ls() if verify_ls else {"skipped": True}
        return {
            "drive_prefix": f"{self.drive_rel_prefix}/final_package/",
            "staged_count": len(staged) + 1,
            "final_sha256_manifest": str(final_sha_path),
            "push": push_res,
            "post_push_dry_run": dry_check,
            "ls_verification": ls_res,
        }


def run_smoke_probe(
    *,
    run_name: str = "v3_auto_20261225_probe",
    lexvard_root: Path = DEFAULT_LEXVARD_ROOT,
    gdrive_bin: str = DEFAULT_GDRIVE_BIN,
) -> dict[str, Any]:
    """Run live 1-file Drive smoke upload test and verify presence via dry-run + gdrive ls."""
    uploader = DriveAppendUploader(run_name, lexvard_root=lexvard_root, gdrive_bin=gdrive_bin)
    uploader.run_dir.mkdir(parents=True, exist_ok=True)
    probe_path = uploader.run_dir / "drive_write_probe.json"
    if probe_path.exists():
        ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        probe_path = uploader.run_dir / f"drive_write_probe_{ts_tag}.json"
    payload = {
        "probe": "stage2_autonomous_drive_sink_smoke",
        "created_at_utc": utc_now_iso(),
        "run_name": run_name,
        "drive_path": f"remote:{uploader.drive_rel_prefix}/{probe_path.name}",
        "policy": "append_only_ignore_existing",
    }
    probe_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    probe_sha = sha256_file(probe_path)

    push_res = uploader.push_lexvard(dry_run=False, async_push=False)
    dry_after = uploader.push_lexvard(dry_run=True)
    ls_res = uploader.verify_via_ls()
    tail = dry_after.get("stdout_tail") or ""
    zero_pending = "Transferred:            0 / 0" in tail or "0 B / 0 B" in tail or "Transferred:          \t0 B / 0 B" in tail or "0 / 0" in tail
    passed = (
        push_res.get("returncode") == 0
        and ls_res.get("returncode") == 0
        and bool(ls_res.get("found_runs_dir"))
        and zero_pending
    )
    return {
        "passed": passed,
        "local_probe_path": str(probe_path),
        "drive_probe_path": f"remote:{uploader.drive_rel_prefix}/{probe_path.name}",
        "sha256": probe_sha,
        "push": push_res,
        "post_push_dry_run_zero_pending": zero_pending,
        "post_push_dry_run_tail": tail[-500:],
        "ls_verification": ls_res,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Append-only Google Drive sink helper for autonomous V3 runs.")
    p.add_argument("--smoke-probe", action="store_true", help="Run live 1-file Drive upload smoke test and verify.")
    p.add_argument("--run-name", default="v3_auto_20261225_probe")
    p.add_argument("--gdrive-bin", default=DEFAULT_GDRIVE_BIN)
    args = p.parse_args(argv)
    if args.smoke_probe:
        res = run_smoke_probe(run_name=args.run_name, gdrive_bin=args.gdrive_bin)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
