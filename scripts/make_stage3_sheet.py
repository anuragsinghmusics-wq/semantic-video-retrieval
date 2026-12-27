"""Render a Stage 3 decision contact sheet showing FOUND (green) vs NOT_FOUND (red)."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.video_io import SUPPORTED_VIDEO_EXTENSIONS, extract_frame_at_time

NEG_GT = {"Q14", "Q16", "Q18", "Q20"}


def find_video_path(videos_dir: Path, video_id: str) -> Path:
    for ext in sorted(SUPPORTED_VIDEO_EXTENSIONS):
        cand = videos_dir / f"{video_id}{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Video '{video_id}' not found in {videos_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--query-ids", nargs="*", default=None)
    args = parser.parse_args()

    diags = json.loads(Path(args.diagnostics).read_text(encoding="utf-8"))
    if args.query_ids:
        keep = set(args.query_ids)
        diags = [d for d in diags if d["id"] in keep]

    n = len(diags)
    cols = min(4, max(1, n))
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.0 * cols, 3.85 * rows), facecolor="#111418")
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, d in zip(axes_list, diags):
        qid = d["id"]
        best = d["best"]
        ver = d["verification"]
        vid, ts = best["video_id"], float(best["time_s"])
        status = ver["decision"]
        lo = float(ver["logodds"])
        sig = float(best["score"])
        gt = "NEG" if qid in NEG_GT else "POS"

        img, _ = extract_frame_at_time(find_video_path(Path(args.videos), vid), ts)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])

        edge = "#22c55e" if status == "FOUND" else "#ef4444"
        for sp in ax.spines.values():
            sp.set_edgecolor(edge)
            sp.set_linewidth(3.0)

        short_q = "\n".join(textwrap.wrap(d["text"], width=44)[:2])
        ax.set_title(
            f"{qid} [{gt}] -> {status}  |  {vid}@{ts:.1f}s\n"
            f"SigLIP={sig:+.3f}  VLM_lo={lo:+.2f} (tau={ver['threshold']:.2f})\n{short_q}",
            fontsize=8.0,
            color="#dcfce7" if status == "FOUND" else "#fee2e2",
            loc="left",
            pad=6,
        )

    for ax in axes_list[n:]:
        ax.axis("off")

    fig.suptitle(
        "Stage 3 Negative-Query Verification — SmolVLM-256M Yes/No Log-Odds (CALIB tau = -3.95)",
        fontsize=13,
        fontweight="bold",
        color="#ffffff",
        y=0.99,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91 if rows > 2 else 0.86, bottom=0.02, wspace=0.08, hspace=0.45)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[stage3_sheet] Saved {out_path} ({n} queries)")


if __name__ == "__main__":
    main()
