"""Unit tests for canonical epoch CSV union-merging."""

from __future__ import annotations

import csv
from pathlib import Path

from training.telemetry.csv_merge import main as csv_merge_main
from training.telemetry.csv_merge import merge_epoch_csv_files


def test_merge_aligns_legacy_28_col_to_14_col_by_name(tmp_path: Path) -> None:
    """Legacy 28-column rows map by header name into 14-column target layout."""
    legacy = tmp_path / "legacy.csv"
    legacy.write_text(
        "Epoch,Train_Loss,Val_Loss,LR,PSNR,SSIM,MAE,Quality_Score,Res,Data\n"
        "1,0.01,0.02,0.0001,0.0,0.0,0.085,1176.4,128,0.15\n"
        "90,0.0005,0.0007,0.000003,0.0,0.0,0.045,2222.2,128,1.00\n",
        encoding="utf-8",
    )
    target = tmp_path / "metrics.csv"
    target.write_text(
        "Epoch,Train_Loss,Val_Loss,LR,MAE,Quality_Score,Res,Data\n"
        "91,0.00049,0.00065,0.000003,0.0452,2210.4,128,1.00\n",
        encoding="utf-8",
    )

    changed = merge_epoch_csv_files(target, legacy, prefer_last=False)
    assert changed is True

    with target.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["Epoch"]) for r in rows] == [1, 90, 91]
    assert rows[0]["MAE"] == "0.085"
    assert rows[1]["Quality_Score"] == "2222.2"
    assert rows[2]["MAE"] == "0.0452"


def test_merge_respects_prefer_last_and_max_epoch(tmp_path: Path) -> None:
    """Duplicate epochs follow prefer_last and epochs above max_epoch are dropped."""
    target = tmp_path / "metrics.csv"
    target.write_text("Epoch,MAE\n1,0.09\n2,0.08\n183,0.01\n", encoding="utf-8")
    donor = tmp_path / "donor.csv"
    donor.write_text("Epoch,MAE\n2,0.07\n3,0.06\n55,0.02\n", encoding="utf-8")

    merge_epoch_csv_files(target, donor, prefer_last=True, max_epoch=50)
    with target.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(int(r["Epoch"]), r["MAE"]) for r in rows] == [(1, "0.09"), (2, "0.07"), (3, "0.06")]


def test_cli_merge_prefer_target(tmp_path: Path) -> None:
    """CLI merges donors into target while preserving target rows under --prefer-target."""
    target = tmp_path / "history.csv"
    target.write_text("epoch,mae\n95,0.044\n", encoding="utf-8")
    donor = tmp_path / "donor.csv"
    donor.write_text("epoch,mae\n94,0.046\n95,0.999\n", encoding="utf-8")

    rc = csv_merge_main([str(target), str(donor), "--prefer-target"])
    assert rc == 0
    with target.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(int(r["epoch"]), r["mae"]) for r in rows] == [(94, "0.046"), (95, "0.044")]
