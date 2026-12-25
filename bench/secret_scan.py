"""Fail-closed secret & public-release leak scanner for staged Git diffs and repository files.

Scans for:
- Hugging Face, GitHub, Modal, and Google OAuth tokens
- Private key blocks and credential-bearing URLs
- Private host/infra paths, internal IPs, billing/credit figures, and leaked account identifiers
- Also runs `gitleaks` automatically if installed on PATH.

NEVER echoes matched secret strings; reports ONLY file, line number, and rule ID.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Patterns are assembled from fragments so this scanner file never self-triggers when scanned.
SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HF_TOKEN", re.compile(r"\bhf" + r"_[A-Za-z0-9]{10,}\b")),
    ("GITHUB_PAT_CLASSIC", re.compile(r"\bghp" + r"_[A-Za-z0-9]{10,}\b")),
    ("GITHUB_PAT_FINE_GRAINED", re.compile(r"\bgithub" + r"_pat_[A-Za-z0-9_]{10,}\b")),
    ("GOOGLE_OAUTH_ACCESS_TOKEN", re.compile(r"\bya29" + r"\.[A-Za-z0-9_\-]{10,}\b")),
    ("MODAL_TOKEN", re.compile(r"\b(?:ak|as)" + r"-[A-Za-z0-9]{16,}\b")),
    ("PRIVATE_KEY_HEADER", re.compile(r"-----BEGIN [A-Z0-9 ]*PRI" + r"VATE KEY-----")),
    ("CREDENTIAL_URL", re.compile(r"https?://[^\s/:@]+:[^\s/@]+@[^\s/]+")),
    ("LEAKED_MODAL_USER", re.compile(r"zhig" + r"333", re.IGNORECASE)),
    ("LEAKED_MODAL_APP_URL", re.compile(r"modal\.com/" + r"apps/", re.IGNORECASE)),
    ("LEAKED_HOME_PATH", re.compile(r"/home/" + r"ubuntu")),
    ("LEAKED_RCLONE_REMOTE", re.compile(r"dot_" + r"gdrive_dr", re.IGNORECASE)),
    ("LEAKED_RCLONE_CONF", re.compile(r"rclone\." + r"conf", re.IGNORECASE)),
    ("LEAKED_DEPLOY_KEY", re.compile(r"dot_" + r"github_deploy", re.IGNORECASE)),
    ("LEAKED_BILLING_AMOUNT", re.compile(r"\$(?:25\.13|27\.00|30\.00)\b")),
    ("LEAKED_RENTAL_RATE", re.compile(r"\$(?:2\.69|3\.39|7\.49)/hr\b", re.IGNORECASE)),
    ("LEAKED_COLAB_BALANCE_KEY", re.compile(r"current" + r"Balance")),
    ("LEAKED_PRIVATE_IPV4", re.compile(r"\b172\." + r"31\.\d{1,3}\.\d{1,3}\b")),
)

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}


@dataclass(frozen=True)
class SecretFinding:
    location: str
    line_number: int
    rule_id: str


def scan_text(text: str, location: str) -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_id, pattern in SECRET_RULES:
            if pattern.search(line):
                findings.append(SecretFinding(location=location, line_number=lineno, rule_id=rule_id))
    return findings


def _list_repo_non_ignored_files(repo_dir: Path) -> list[Path] | None:
    if not (repo_dir / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    out: list[Path] = []
    for rel in proc.stdout.splitlines():
        if not rel.strip():
            continue
        p = repo_dir / rel
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts):
            out.append(p)
    return sorted(out)


def scan_paths(paths: Iterable[Path]) -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    for root in paths:
        if root.is_file():
            files = [root]
        else:
            git_files = _list_repo_non_ignored_files(root)
            if git_files is not None:
                files = git_files
            else:
                files = [
                    p
                    for p in root.rglob("*")
                    if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
                ]
        for file_path in sorted(files):
            try:
                raw = file_path.read_bytes()
                if b"\x00" in raw[:8192]:
                    continue
                text = raw.decode("utf-8", errors="ignore")
            except OSError:
                continue
            findings.extend(scan_text(text, str(file_path)))
    return findings


def scan_staged_git_diff(repo_dir: Path) -> list[SecretFinding]:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "diff", "--cached", "--unified=0"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff --cached failed: {proc.stderr.strip()}")
    findings: list[SecretFinding] = []
    current_file = "<staged-diff>"
    for lineno, line in enumerate(proc.stdout.splitlines(), start=1):
        if line.startswith("+++ b/"):
            current_file = line[6:]
            continue
        if line.startswith("+") and not line.startswith("+++"):
            for rule_id, pattern in SECRET_RULES:
                if pattern.search(line[1:]):
                    findings.append(SecretFinding(location=current_file, line_number=lineno, rule_id=rule_id))
    return findings


def run_gitleaks_if_available(repo_dir: Path, staged: bool) -> tuple[bool, str]:
    gitleaks_bin = shutil.which("gitleaks")
    if not gitleaks_bin:
        return True, "gitleaks not installed; regex scanner enforced."
    cfg_args = ["--config", str(repo_dir / ".gitleaks.toml")] if (repo_dir / ".gitleaks.toml").is_file() else []
    cmd = (
        [gitleaks_bin, "protect", "--staged", "--redact", "--no-banner", *cfg_args]
        if staged
        else [gitleaks_bin, "detect", "--no-git", "--source", str(repo_dir), "--redact", "--no-banner", *cfg_args]
    )
    proc = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return False, "gitleaks detected potential secret(s) (redacted)."
    return True, "gitleaks passed."


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fail-closed secret & leak scanner (never echoes secret values).")
    p.add_argument("--repo-dir", type=Path, default=Path("."))
    p.add_argument("--staged", action="store_true", help="Scan staged git diff.")
    p.add_argument("--all", action="store_true", help="Scan all tracked and non-ignored repository files.")
    p.add_argument("paths", nargs="*", type=Path, help="Specific files/dirs to scan.")
    args = p.parse_args(argv)

    findings: list[SecretFinding] = []
    if args.staged:
        findings.extend(scan_staged_git_diff(args.repo_dir))
    if args.all or not args.staged:
        targets = args.paths if args.paths else [args.repo_dir]
        findings.extend(scan_paths(targets))

    gl_ok, gl_msg = run_gitleaks_if_available(args.repo_dir, staged=args.staged)
    if findings or not gl_ok:
        for f in findings:
            print(f"SECRET_BLOCKED rule={f.rule_id} location={f.location}:{f.line_number}", file=sys.stderr)
        if not gl_ok:
            print(f"SECRET_BLOCKED {gl_msg}", file=sys.stderr)
        return 1

    print(f"SECRET_SCAN_PASSED (0 findings; {gl_msg})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
