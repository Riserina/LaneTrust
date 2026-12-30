"""Download all 9 Stage 2 Colab checkpoints from Google Drive into experiments/."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

FOLDERS = [
    ("stage2_seglane_r34_full_s42", "https://drive.google.com/drive/folders/1bGHEvOXvy_yGm8Y8PoEG7PSPA94kCznA", 70_000_000, False),
    ("stage2_seglane_r34_full_s43", "https://drive.google.com/drive/folders/1UG0EWC2ddISgLpu0UWsjPSeWhw47wM17", 70_000_000, False),
    ("stage2_seglane_r34_full_s44", "https://drive.google.com/drive/folders/17qlIAhjBY5Rh5fO0fBLB78FwZCokJX6N", 70_000_000, False),
    ("stage2_seglane_r34_strict_oof3_f0", "https://drive.google.com/drive/folders/1FW2dmkQHWoIg60qKx5tPxwFA1fE-waDO", 70_000_000, True),
    ("stage2_seglane_r34_strict_oof3_f1", "https://drive.google.com/drive/folders/12dUAhv5Is2JsDJ0ezS-mNUv9X30FmWuL", 70_000_000, True),
    ("stage2_seglane_r34_strict_oof3_f2", "https://drive.google.com/drive/folders/1c4_RNUBp1BsUQBcq7-vkM2sukbb-ENJx", 70_000_000, True),
    ("stage2_ufldv2_strict_oof3_f0", "https://drive.google.com/drive/folders/1gDox0vaI_X7ebSzRW7qsFC-aXM1kTGHy", 700_000_000, True),
    ("stage2_ufldv2_strict_oof3_f1", "https://drive.google.com/drive/folders/1TstpF0sAX7c56mWO--cdz8-OoVRAMhAP", 700_000_000, True),
    ("stage2_ufldv2_strict_oof3_f2", "https://drive.google.com/drive/folders/1OafISxoa-kMyeoueAIhN26F-YE3uIJ4K", 700_000_000, True),
]


def _dl_folder(item: tuple[str, str, int, bool]) -> str:
    name, url, min_bytes, needs_oof = item
    dest = Path("experiments") / name
    dest.mkdir(parents=True, exist_ok=True)
    pth = dest / "model_final.pth"
    meta = dest / "train_meta.json"
    oof = dest / "oof_val_list.txt"

    def _ready() -> bool:
        ok = pth.exists() and pth.stat().st_size >= min_bytes and meta.exists()
        if needs_oof:
            ok = ok and oof.exists()
        return ok

    if _ready():
        return f"[SKIP] {name} ({pth.stat().st_size / 1e6:.1f} MB)"

    for stale in dest.glob("*.gdown.part"):
        stale.unlink(missing_ok=True)

    t0 = time.perf_counter()
    print(f"[START] {name} ...", flush=True)
    cmd = [
        sys.executable, "-m", "gdown",
        "--folder", url,
        "-O", str(dest),
        "--no-cookies",
        "--retries", "3",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not _ready():
        # Retry once without --no-cookies in case Drive requires confirmation token
        res2 = subprocess.run(
            [sys.executable, "-m", "gdown", "--folder", url, "-O", str(dest), "--retries", "3"],
            capture_output=True, text=True,
        )
        if res2.returncode != 0 or not _ready():
            raise RuntimeError(
                f"Download failed for {name}:\nSTDOUT: {res2.stdout[-400:]}\nSTDERR: {res2.stderr[-400:]}"
            )

    dt = time.perf_counter() - t0
    mb = pth.stat().st_size / (1024 ** 2)
    return f"[DONE] {name} ({mb:.1f} MB in {dt:.1f}s)"


def main() -> None:
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_dl_folder, it) for it in FOLDERS]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)

    print(f"\n=== ALL 9 STAGE 2 CHECKPOINTS READY IN {(time.perf_counter() - t_all)/60:.1f} min ===", flush=True)
    for name, _, _, needs_oof in FOLDERS:
        dest = Path("experiments") / name
        pth = dest / "model_final.pth"
        meta = json.loads((dest / "train_meta.json").read_text(encoding="utf-8"))
        hist = meta.get("history", [])
        last_loss = hist[-1].get("train_loss", float("nan")) if hist else float("nan")
        oof_flag = f"oof_lines={len((dest/'oof_val_list.txt').read_text().splitlines())}" if needs_oof else "full"
        print(f"  {name:34s} | {pth.stat().st_size/(1024**2):6.1f} MB | ep={meta.get('epochs')} | loss={last_loss:.4f} | {oof_flag}", flush=True)


if __name__ == "__main__":
    main()
