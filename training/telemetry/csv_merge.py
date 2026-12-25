"""Canonical epoch-keyed CSV union-merger for ``metrics.csv`` and ``history.csv``.

Aligns columns by header name across legacy and current layouts, merges rows
by integer ``Epoch``/``epoch`` in ascending order, and writes atomically only
when content changes.
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _read_header(path: Path) -> list[str]:
    """Return the stripped CSV header of ``path``, or ``[]`` when absent/empty."""
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            row = next(csv.reader(handle), None)
            return [col.strip() for col in row if col is not None] if row else []
    except (OSError, csv.Error) as exc:
        logger.debug("Skipping unreadable CSV header %s: %s", path, exc)
        return []


def _resolve_headers(
    target_path: Path,
    donor_paths: tuple[Path, ...],
    target_headers: list[str] | None,
) -> list[str]:
    """Choose the canonical header list, preserving superset/new columns from donors."""
    if target_headers:
        return [col.strip() for col in target_headers if col.strip()]
    base = _read_header(target_path)
    seen = {col.lower() for col in base}
    for donor in donor_paths:
        donor_header = _read_header(donor)
        if not donor_header:
            continue
        donor_lower = {col.lower() for col in donor_header}
        if not base or (seen.issubset(donor_lower) and len(donor_header) > len(base)):
            base = list(donor_header)
            seen = donor_lower
            continue
        for col in donor_header:
            if col.lower() not in seen:
                base.append(col)
                seen.add(col.lower())
    return base


def _extract_epoch(row: dict[str | None, str | None]) -> int | None:
    """Parse integer epoch from a DictReader row, or ``None`` if invalid."""
    raw = row.get("Epoch")
    if raw is None:
        raw = row.get("epoch")
    if raw is None:
        for key, value in row.items():
            if key is not None and key.strip().lower() == "epoch":
                raw = value
                break
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        epoch = int(text)
    except ValueError:
        try:
            epoch = int(float(text))
        except ValueError:
            return None
    return epoch if epoch >= 0 else None


def _align_row(
    row: dict[str | None, str | None],
    headers: list[str],
    epoch_col: str,
    epoch: int,
    missing_default: str,
) -> list[str]:
    """Map one DictReader row onto ``headers`` by exact or case-insensitive name."""
    lowered: dict[str, str] = {}
    for key, value in row.items():
        if key is None or value is None:
            continue
        lowered[key.strip().lower()] = value.strip()

    aligned: list[str] = []
    for col in headers:
        if col == epoch_col:
            aligned.append(str(epoch))
            continue
        exact = row.get(col)
        if exact is not None and exact.strip() != "":
            aligned.append(exact.strip())
            continue
        fallback = lowered.get(col.lower(), "")
        aligned.append(fallback if fallback != "" else missing_default)
    return aligned


def _collect_rows(
    sources: list[Path],
    headers: list[str],
    epoch_col: str,
    missing_default: str,
    max_epoch: int | None,
) -> dict[int, list[str]]:
    """Read and align rows from ``sources``; later sources overwrite earlier duplicates."""
    by_epoch: dict[int, list[str]] = {}
    for src in sources:
        if not src.is_file():
            continue
        try:
            with src.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    epoch = _extract_epoch(row)
                    if epoch is None:
                        continue
                    if max_epoch is not None and epoch > max_epoch:
                        continue
                    by_epoch[epoch] = _align_row(row, headers, epoch_col, epoch, missing_default)
        except (OSError, csv.Error) as exc:
            logger.warning("Skipping unreadable CSV source %s: %s", src, exc)
            continue
    return by_epoch


def _render_rows(headers: list[str], by_epoch: dict[int, list[str]]) -> str:
    """Serialize ``headers`` and sorted ``by_epoch`` rows as UTF-8 CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for epoch in sorted(by_epoch):
        writer.writerow(by_epoch[epoch])
    return buf.getvalue()


def merge_epoch_csv_files(
    target_path: Path,
    *donor_paths: Path,
    target_headers: list[str] | None = None,
    prefer_last: bool = True,
    max_epoch: int | None = None,
) -> bool:
    """Union-merge epoch-keyed CSV files by header name into ``target_path``.

    Returns ``True`` when ``target_path`` was created or modified, ``False`` otherwise.
    """
    headers = _resolve_headers(target_path, donor_paths, target_headers)
    if not headers:
        return False

    epoch_col = "Epoch" if "Epoch" in headers else ("epoch" if "epoch" in headers else headers[0])
    missing_default = "0.0000" if headers[0] == "Epoch" else ""
    sources = [target_path, *donor_paths] if prefer_last else [*donor_paths, target_path]
    by_epoch = _collect_rows(sources, headers, epoch_col, missing_default, max_epoch)
    rendered = _render_rows(headers, by_epoch)

    if target_path.is_file():
        try:
            if target_path.read_text(encoding="utf-8") == rendered:
                return False
        except OSError as exc:
            logger.debug("Existing CSV %s could not be read before rewrite: %s", target_path, exc)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(rendered, encoding="utf-8")
    os.replace(tmp_path, target_path)
    return True


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``python -m training.telemetry.csv_merge``."""
    parser = argparse.ArgumentParser(description="Union-merge epoch-keyed telemetry CSV files.")
    parser.add_argument("target", type=Path, help="Destination CSV path.")
    parser.add_argument("donors", nargs="*", type=Path, help="Donor CSV paths to merge.")
    parser.add_argument("--max-epoch", type=int, default=None, help="Maximum epoch to retain.")
    parser.add_argument(
        "--prefer-target",
        action="store_true",
        help="Keep target rows on duplicate epochs instead of preferring later donors.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for merging epoch CSVs."""
    args = _build_parser().parse_args(argv)
    merge_epoch_csv_files(
        args.target,
        *args.donors,
        prefer_last=not args.prefer_target,
        max_epoch=args.max_epoch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
