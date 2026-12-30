"""Clean 2-worker parallel subprocess downloader for the 6 Colab L4 checkpoints (zero cookie lock)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MODELS = [
    ("1a_uzW3h0ZsXcDg79oj2Jv8ck_NI6_ivv", "experiments/phase_b_ufldv2_oof3_f0/model_final.pth"),
    ("1kdDyyEqeXlnFWK-S2bhPGEs1d3PmrSDC", "experiments/phase_b_ufldv2_oof3_f1/model_final.pth"),
    ("1sk0uiRKRG1w5S_yduobpIajPeRCUALmb", "experiments/phase_b_ufldv2_oof3_f2/model_final.pth"),
    ("1Oy6Nn4TUC0TKIOg1YFAXur7JcAWWzpeC", "experiments/phase_b_ufldv2_full_s42/model_final.pth"),
    ("1L5HzPlELOfpFKHSF-a8DPqwcMA8gUrQP", "experiments/phase_b_ufldv2_full_s43/model_final.pth"),
    ("1h3mq_-fOmkkPNVXA8NHsduyf8UY1cJp0", "experiments/phase_b_ufldv2_full_s44/model_final.pth"),
]


def _dl_one(item: tuple[str, str]) -> str:
    fid, dest = item
    p = Path(dest)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Clean stale partial files
    for stale in p.parent.glob("*.gdown.part"):
        stale.unlink(missing_ok=True)
    if p.exists() and p.stat().st_size > 100_000_000:
        return f"[SKIP] {dest} ({p.stat().st_size / 1e6:.1f} MB)"
    t0 = time.perf_counter()
    print(f"[START] {dest} ...", flush=True)
    cmd = [
        sys.executable, "-m", "gdown",
        f"https://drive.google.com/uc?id={fid}",
        "-O", str(p),
        "--no-cookies",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not p.exists():
        raise RuntimeError(f"Download failed for {dest}: {res.stderr[-400:]}")
    dt = time.perf_counter() - t0
    mb = p.stat().st_size / (1024 ** 2)
    return f"[DONE] {dest} ({mb:.1f} MB in {dt:.1f}s, {mb/max(0.1,dt):.2f} MB/s)"


def main() -> None:
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_dl_one, it) for it in MODELS]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)

    print(f"\n=== ALL 6 MODEL CHECKPOINTS READY IN {(time.perf_counter() - t_all)/60:.1f} min ===", flush=True)
    for _, dest in MODELS:
        p = Path(dest)
        m = json.loads((p.parent / "train_meta.json").read_text(encoding="utf-8"))
        print(f"  {p.parent.name:26s} | {p.stat().st_size/1e6:5.1f} MB | ep={m['epochs']} | loss={m['history'][-1]['train_loss']:.4f}", flush=True)


if __name__ == "__main__":
    main()
