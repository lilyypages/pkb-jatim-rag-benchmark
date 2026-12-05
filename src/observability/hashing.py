"""Utilitas pembuat dan verifikator manifest SHA-256 untuk integritas korpus & split."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


CHUNK_SIZE = 65536


def sha256_bytes(data: bytes) -> str:
    """Hitung digest SHA-256 hex dari bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(file_path: Path | str) -> str:
    """Hitung digest SHA-256 hex dari file secara streaming."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256_manifest(
    files: Iterable[Path | str],
    manifest_path: Path | str,
    base_dir: Path | str | None = None,
) -> dict[str, str]:
    """Tulis file manifest berformat standar `<sha256>  <relative_path>` (sorted)."""
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    root = Path(base_dir).resolve() if base_dir else manifest_file.parent.resolve()

    entries: list[tuple[str, str]] = []
    for item in files:
        path = Path(item).resolve()
        if not path.is_file():
            continue
        digest = sha256_file(path)
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()
        entries.append((rel, digest))

    entries.sort(key=lambda pair: pair[0])
    lines = [f"{digest}  {rel}\n" for rel, digest in entries]
    manifest_file.write_text("".join(lines), encoding="utf-8")
    return {rel: digest for rel, digest in entries}


def verify_sha256_manifest(
    manifest_path: Path | str,
    base_dir: Path | str | None = None,
) -> tuple[bool, list[str]]:
    """Verifikasi seluruh file terhadap manifest SHA-256.

    Returns:
        (is_valid, errors): True jika seluruh file ada dan hash cocok.
    """
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        return False, [f"Manifest tidak ditemukan: {manifest_file}"]

    root = Path(base_dir).resolve() if base_dir else manifest_file.parent.resolve()
    errors: list[str] = []

    for line_no, raw_line in enumerate(manifest_file.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Baris {line_no} tidak valid: {raw_line}")
            continue
        expected_hash, rel_path = parts[0].strip(), parts[1].strip()
        target = root / rel_path
        if not target.is_file():
            errors.append(f"File hilang: {rel_path}")
            continue
        actual_hash = sha256_file(target)
        if actual_hash.lower() != expected_hash.lower():
            # Toleransi khusus perbedaan line-ending Git lintas OS (Windows CRLF vs Linux LF) pada file teks
            matched_eol = False
            if target.suffix.lower() in {".json", ".jsonl", ".txt", ".csv"}:
                raw = target.read_bytes()
                lf_bytes = raw.replace(b"\r\n", b"\n")
                crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
                if expected_hash.lower() in {sha256_bytes(lf_bytes).lower(), sha256_bytes(crlf_bytes).lower()}:
                    matched_eol = True
            if not matched_eol:
                errors.append(
                    f"Hash tidak cocok untuk {rel_path}: expected={expected_hash}, actual={actual_hash}"
                )

    return len(errors) == 0, errors
