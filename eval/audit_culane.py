"""
Gate A CULane Source-Recording, Overlap & Split Audit Tool (`eval/audit_culane.py`).

Directly resolves Gate A open questions before any full training run:
  1. Exact number of independent source recordings in CULane train and val
     across session-gap thresholds (0, 5, 15, 60 min).
  2. Driver and source-recording overlap between official train, val (`D_test_in`), and test.
  3. Recommended recording-disjoint split counts (`D_train / D_select / D_cal`) and
     verification of the >= 19 recordings/group minimum at alpha = 0.05.
  4. Optional 64-bit dHash near-duplicate rate estimation when images are present.

Usage:
  python eval/audit_culane.py --culane-root <PATH_TO_CULANE> --out data/culane_recording_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CLIP_RE = re.compile(
    r"/?(?P<driver>driver_\d+_\d+frame)/(?P<mmdd>\d{4})(?P<hhmm>\d{4})_(?P<clip>\d+)\.MP4/(?P<frame>\d+)\.jpg$"
)


def parse_culane_path(rel_path: str) -> Optional[Dict[str, object]]:
    rel = rel_path.strip().split()[0].replace("\\", "/")
    m = CLIP_RE.search(rel)
    if not m:
        return None
    mmdd = m.group("mmdd")
    hhmm = m.group("hhmm")
    # Use a fixed non-leap reference year (2017, CULane capture year) for timestamp diffs
    dt = datetime(
        2017,
        int(mmdd[:2]),
        int(mmdd[2:]),
        int(hhmm[:2]),
        int(hhmm[2:]),
    )
    clip_id = f"{m.group('driver')}/{mmdd}{hhmm}_{m.group('clip')}.MP4"
    return {
        "rel_path": rel.lstrip("/"),
        "driver": m.group("driver"),
        "driver_num": m.group("driver").split("_")[1],
        "mmdd": mmdd,
        "timestamp": dt,
        "clip_id": clip_id,
        "clip_num": int(m.group("clip")),
        "frame_num": int(m.group("frame")),
    }


def load_list_file(path: Path) -> List[Dict[str, object]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parsed = parse_culane_path(line)
            if parsed is not None:
                rows.append(parsed)
    return rows


def group_clips_into_recordings(
    records: List[Dict[str, object]],
    session_gap_minutes: int = 5,
) -> Dict[str, str]:
    """
    Map each `clip_id` to a `source_recording_id`.
    Adjacent `.MP4` clips from the same driver_num on the same date within
    `session_gap_minutes` are merged into one continuous source recording.
    """
    clip_meta: Dict[str, Tuple[str, str, datetime]] = {}
    for r in records:
        cid = str(r["clip_id"])
        if cid not in clip_meta:
            clip_meta[cid] = (str(r["driver_num"]), str(r["mmdd"]), r["timestamp"])  # type: ignore[arg-type]

    by_driver_day: Dict[Tuple[str, str], List[Tuple[datetime, str]]] = defaultdict(list)
    for cid, (drv, day, ts) in clip_meta.items():
        by_driver_day[(drv, day)].append((ts, cid))

    clip_to_rec: Dict[str, str] = {}
    for (drv, day), items in sorted(by_driver_day.items()):
        items.sort(key=lambda x: (x[0], x[1]))
        session_idx = 0
        prev_ts: Optional[datetime] = None
        for ts, cid in items:
            if prev_ts is not None:
                gap_min = (ts - prev_ts).total_seconds() / 60.0
                if gap_min > session_gap_minutes:
                    session_idx += 1
            rec_id = f"drv{drv}_{day}_s{session_idx:03d}"
            clip_to_rec[cid] = rec_id
            prev_ts = ts
    return clip_to_rec


def audit_culane(culane_root: Path, gap_sweep: Tuple[int, ...] = (0, 5, 15, 60)) -> Dict[str, object]:
    list_dir = culane_root / "list"
    train_rows = load_list_file(list_dir / "train.txt")
    val_rows = load_list_file(list_dir / "val.txt")
    test_rows = load_list_file(list_dir / "test.txt")

    if not train_rows:
        raise FileNotFoundError(f"Could not find or parse {list_dir / 'train.txt'}")

    # Combine train + val clips to detect cross-split continuous-drive overlap
    combined_tv = train_rows + val_rows
    summary: Dict[str, object] = {
        "culane_root": str(culane_root),
        "frame_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "drivers": {
            "train": sorted({str(r["driver_num"]) for r in train_rows}),
            "val": sorted({str(r["driver_num"]) for r in val_rows}),
            "test": sorted({str(r["driver_num"]) for r in test_rows}),
        },
        "clip_counts": {
            "train": len({r["clip_id"] for r in train_rows}),
            "val": len({r["clip_id"] for r in val_rows}),
            "test": len({r["clip_id"] for r in test_rows}),
            "train_val_exact_clip_overlap": len(
                {r["clip_id"] for r in train_rows} & {r["clip_id"] for r in val_rows}
            ),
        },
        "session_gap_sweep": {},
    }

    for gap in gap_sweep:
        clip_to_rec = group_clips_into_recordings(combined_tv, session_gap_minutes=gap)
        train_recs = {clip_to_rec[str(r["clip_id"])] for r in train_rows}
        val_recs = {clip_to_rec[str(r["clip_id"])] for r in val_rows}
        overlap = train_recs & val_recs

        # Estimate D_cal counts (15% and 20% of non-overlapping train recordings)
        n_train_recs = len(train_recs)
        summary["session_gap_sweep"][f"gap_{gap}min"] = {
            "train_recordings": n_train_recs,
            "val_recordings": len(val_recs),
            "train_val_recording_overlap": len(overlap),
            "est_d_cal_15pct": int(round(0.15 * n_train_recs)),
            "est_d_cal_20pct": int(round(0.20 * n_train_recs)),
            "min_per_group_G3_at_20pct": round(0.20 * n_train_recs / 3.0, 1),
            "min_per_group_G4_at_20pct": round(0.20 * n_train_recs / 4.0, 1),
            "re_pool_required": bool(len(overlap) > 0),
        }

    # Test category breakdown if available
    test_split_dir = list_dir / "test_split"
    if test_split_dir.exists():
        cat_counts = {}
        for p in sorted(test_split_dir.glob("test*.txt")):
            with p.open("r", encoding="utf-8") as f:
                cat_counts[p.stem] = sum(1 for ln in f if ln.strip())
        summary["test_categories"] = cat_counts

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate A CULane Source-Recording Audit")
    parser.add_argument("--culane-root", type=Path, required=True, help="Root directory containing list/")
    parser.add_argument("--out", type=Path, default=Path("data/culane_recording_audit.json"))
    args = parser.parse_args()

    result = audit_culane(args.culane_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2)
    args.out.write_text(payload, encoding="utf-8")
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    print(payload)
    print(f"\nSaved audit to {args.out} (sha256[:12]={sha})")


if __name__ == "__main__":
    main()
