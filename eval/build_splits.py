"""
Gate A Deterministic Session-Disjoint Split Builder (`eval/build_splits.py`).

Uses the verified CULane train+val audit (`data/culane_recording_audit.json`):
  - Official CULane val (54 clips) is 100% driver_23 from a single continuous
    driving session (`drv23_0517_s000`) starting 3 min after official train clip 0717.
  - Per `proposal.md` §3 Step 1 contingency rule, we re-pool official train + val
    (759 3-min `.MP4` clips across 34 continuous sessions, 98,555 frames) and split:
      1. Strictly SESSION-DISJOINT (`gap = 5 min`) across:
           - `D_train`     (20 sessions, 397 clips, 50,938 frames)
           - `D_select`    ( 5 sessions, 121 clips, 17,418 frames)
           - `D_eval_pool` ( 9 sessions, 241 clips, 30,199 frames)
      2. Within `D_eval_pool` (zero session overlap with train/select), draw an
         exchangeable 50/50 clip-level split (seed=42) into:
           - `D_cal`       (~120 3-min clips)
           - `D_test_in`   (~121 3-min clips, frozen until final locked evaluation)
      3. Within `D_select`, also pre-register an internal pilot split
         (`select_fit` / `select_cal` / `select_val`) so pilot & Phase B-C
         diagnostics never touch `D_cal` or `D_test_in`.

Outputs immutable manifests to `eval/splits/` and prints SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

from audit_culane import group_clips_into_recordings, load_list_file

# Pre-registered session assignments across all 34 continuous sessions (gap=5min)
# Balanced across all three development drivers (driver_23, driver_161, driver_182)
SELECT_SESSIONS: Set[str] = {
    "drv23_0516_s002",   # 71 clips, 12661 frames
    "drv161_0603_s002",  # 35 clips,  2057 frames
    "drv182_0601_s003",  #  5 clips,   900 frames
    "drv182_0601_s004",  #  5 clips,   900 frames
    "drv182_0601_s005",  #  5 clips,   900 frames
}

EVAL_POOL_SESSIONS: Set[str] = {
    "drv23_0517_s000",   # 102 clips, 18315 frames (entire May 17 drive, formerly split train/val)
    "drv161_0604_s000",  #  65 clips,  3887 frames
    "drv161_0603_s003",  #  44 clips,  2597 frames
    "drv182_0601_s015",  #   5 clips,   900 frames
    "drv182_0601_s016",  #   5 clips,   900 frames
    "drv182_0601_s017",  #   5 clips,   900 frames
    "drv182_0601_s018",  #   5 clips,   900 frames
    "drv182_0601_s019",  #   5 clips,   900 frames
    "drv182_0601_s020",  #   5 clips,   900 frames
}


def build_splits(culane_root: Path, out_dir: Path, seed: int = 42) -> Dict[str, object]:
    list_dir = culane_root / "list"
    tr = load_list_file(list_dir / "train.txt")
    va = load_list_file(list_dir / "val.txt")
    all_tv = tr + va
    if not all_tv:
        raise FileNotFoundError(f"Missing CULane list files in {list_dir}")

    clip_to_sess = group_clips_into_recordings(all_tv, session_gap_minutes=5)
    all_sessions = set(clip_to_sess.values())

    assert SELECT_SESSIONS.issubset(all_sessions), "Invalid SELECT_SESSIONS"
    assert EVAL_POOL_SESSIONS.issubset(all_sessions), "Invalid EVAL_POOL_SESSIONS"
    assert len(SELECT_SESSIONS & EVAL_POOL_SESSIONS) == 0, "Session overlap!"

    train_sessions = all_sessions - SELECT_SESSIONS - EVAL_POOL_SESSIONS

    # Group clips by macro-split
    clips_by_macro: Dict[str, List[str]] = defaultdict(list)
    for cid, sess in sorted(clip_to_sess.items()):
        if sess in train_sessions:
            clips_by_macro["train"].append(cid)
        elif sess in SELECT_SESSIONS:
            clips_by_macro["select"].append(cid)
        else:
            clips_by_macro["eval_pool"].append(cid)

    # Exchangeable 50/50 clip split inside D_eval_pool (D_cal vs D_test_in)
    rng = np.random.default_rng(seed)
    eval_clips = sorted(clips_by_macro["eval_pool"])
    perm = rng.permutation(len(eval_clips))
    half = len(eval_clips) // 2
    cal_clips = {eval_clips[i] for i in perm[:half]}
    test_in_clips = {eval_clips[i] for i in perm[half:]}

    # Internal pilot split inside D_select (select_fit 40% / select_cal 30% / select_val 30%)
    sel_clips = sorted(clips_by_macro["select"])
    perm_s = rng.permutation(len(sel_clips))
    n_s = len(sel_clips)
    s1 = int(round(0.40 * n_s))
    s2 = int(round(0.70 * n_s))
    sel_fit = {sel_clips[i] for i in perm_s[:s1]}
    sel_cal = {sel_clips[i] for i in perm_s[s1:s2]}
    sel_val = {sel_clips[i] for i in perm_s[s2:]}

    # Assign each frame
    split_frames: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in all_tv:
        cid = str(r["clip_id"])
        sess = clip_to_sess[cid]
        entry = {
            "rel_path": str(r["rel_path"]),
            "clip_id": cid,
            "session_id": sess,
            "driver": str(r["driver"]),
        }
        if sess in train_sessions:
            split_frames["train"].append(entry)
        elif sess in SELECT_SESSIONS:
            split_frames["select"].append(entry)
            if cid in sel_fit:
                split_frames["select_fit"].append(entry)
            elif cid in sel_cal:
                split_frames["select_cal"].append(entry)
            else:
                split_frames["select_val"].append(entry)
        elif cid in cal_clips:
            split_frames["cal"].append(entry)
        else:
            split_frames["test_in"].append(entry)

    # Strict assertions: zero leakage
    s_tr = {e["session_id"] for e in split_frames["train"]}
    s_se = {e["session_id"] for e in split_frames["select"]}
    s_ca = {e["session_id"] for e in split_frames["cal"]}
    s_ti = {e["session_id"] for e in split_frames["test_in"]}
    assert len(s_tr & s_se) == 0
    assert len(s_tr & (s_ca | s_ti)) == 0
    assert len(s_se & (s_ca | s_ti)) == 0
    assert len(cal_clips & test_in_clips) == 0

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {
        "seed": seed,
        "session_gap_minutes": 5,
        "protocol_note": (
            "Official CULane train+val re-pooled because official val is 100% driver_23 "
            "from a single continuous session (drv23_0517_s000) starting immediately (0-min gap; "
            "0 exact clip overlap) after the last driver_23 official training clip. "
            "train, select, and (cal U test_in) are strictly session-disjoint; "
            "cal and test_in are exchangeable 3-min clip units within held-out sessions."
        ),
        "splits": {},
        "checksums": {},
    }

    for name in ("train", "select", "select_fit", "select_cal", "select_val", "cal", "test_in"):
        rows = split_frames[name]
        # Write plain list txt (compatible with UFLDv2 / CLRNet / CLRerNet)
        txt_path = out_dir / f"culane_{name}.txt"
        txt_content = "\n".join("/" + r["rel_path"] for r in rows) + "\n"
        txt_path.write_text(txt_content, encoding="utf-8")

        # Write full metadata JSONL
        meta_path = out_dir / f"culane_{name}_meta.jsonl"
        meta_content = "\n".join(json.dumps(r) for r in rows) + "\n"
        meta_path.write_text(meta_content, encoding="utf-8")

        summary["splits"][name] = {
            "frames": len(rows),
            "clips": len({r["clip_id"] for r in rows}),
            "sessions": len({r["session_id"] for r in rows}),
            "drivers": dict(sorted(Counter(r["driver"] for r in rows).items())),
        }
        summary["checksums"][f"culane_{name}.txt"] = hashlib.sha256(txt_content.encode("utf-8")).hexdigest()[:16]

    manifest_path = out_dir / "split_manifest.json"
    manifest_text = json.dumps(summary, indent=2)
    manifest_path.write_text(manifest_text, encoding="utf-8")
    summary["manifest_sha256"] = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()[:16]
    return summary


if __name__ == "__main__":
    res = build_splits(Path("datasets/CULane"), Path("eval/splits"), seed=42)
    print(json.dumps(res, indent=2))
