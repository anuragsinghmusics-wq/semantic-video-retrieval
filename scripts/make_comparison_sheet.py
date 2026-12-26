"""Generate side-by-side Before (Stage 1) vs After (Stage 2) comparison sheet."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.video_io import SUPPORTED_VIDEO_EXTENSIONS, extract_frame_at_time


def find_video_path(videos_dir: Path, video_id: str) -> Path:
    for ext in sorted(SUPPORTED_VIDEO_EXTENSIONS):
        candidate = videos_dir / f"{video_id}{ext}"
        if candidate.exists():
            return candidate
    for p in videos_dir.iterdir():
        if p.is_file() and p.stem == video_id and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            return p
    raise FileNotFoundError(f"Video '{video_id}' not found in {videos_dir}")


def build_comparison_sheet(
    videos_dir: Path,
    queries_path: Path,
    before_diag_path: Path,
    after_diag_path: Path,
    out_path: Path,
    query_ids: list[str] | None = None,
    title: str = "Stage 1 Baseline (CenterCrop 1×) vs Stage 2 Multi-Scale Tiled (No Crop + 3×2)",
) -> None:
    queries = {q["id"]: q["text"] for q in json.loads(queries_path.read_text(encoding="utf-8"))}
    before = {d["id"]: d for d in json.loads(before_diag_path.read_text(encoding="utf-8"))}
    after = {d["id"]: d for d in json.loads(after_diag_path.read_text(encoding="utf-8"))}

    ids = query_ids or list(queries.keys())
    rows = len(ids)
    fig, axes = plt.subplots(rows, 2, figsize=(12.6, 3.65 * rows), facecolor="#111418")
    if rows == 1:
        axes = [axes]

    for row_axes, qid in zip(axes, ids):
        ax_b, ax_a = row_axes
        b_best = before[qid]["best"]
        a_best = after[qid]["best"]
        qtext = queries.get(qid, "")
        short_q = " / ".join(textwrap.wrap(qtext, width=80)[:2])

        # Before panel
        img_b, _ = extract_frame_at_time(find_video_path(videos_dir, b_best["video_id"]), float(b_best["time_s"]))
        ax_b.imshow(img_b)
        ax_b.set_xticks([])
        ax_b.set_yticks([])
        changed = (b_best["video_id"] != a_best["video_id"]) or (abs(float(b_best["time_s"]) - float(a_best["time_s"])) > 2.0)
        b_color = "#f97316" if changed else "#3a424d"
        for sp in ax_b.spines.values():
            sp.set_edgecolor(b_color)
            sp.set_linewidth(2.0 if changed else 1.1)
        ax_b.set_title(
            f"BEFORE  {qid} | {b_best['video_id']} @ {float(b_best['time_s']):.2f}s | cos={float(b_best['score']):.4f}\n{short_q}",
            fontsize=8.5,
            color="#f0f4f8",
            loc="left",
            pad=6,
        )

        # After panel (with winning tile box drawn!)
        img_a, _ = extract_frame_at_time(find_video_path(videos_dir, a_best["video_id"]), float(a_best["time_s"]))
        ax_a.imshow(img_a)
        box_norm = a_best.get("best_tile_box_norm")
        tile_id = a_best.get("best_tile_id", "global")
        if box_norm and tile_id != "global":
            w, h = img_a.size
            x0, y0, x1, y1 = box_norm
            rect = patches.Rectangle(
                (x0 * w, y0 * h),
                (x1 - x0) * w,
                (y1 - y0) * h,
                linewidth=3.0,
                edgecolor="#22c55e",
                facecolor="none",
            )
            ax_a.add_patch(rect)
        ax_a.set_xticks([])
        ax_a.set_yticks([])
        a_color = "#22c55e" if changed else "#3a424d"
        for sp in ax_a.spines.values():
            sp.set_edgecolor(a_color)
            sp.set_linewidth(2.2 if changed else 1.1)
        tile_info = (
            f"tile={tile_id} (g={a_best['global_score']:.3f}, t={a_best['best_tile_score']:.3f})"
            if a_best.get("best_tile_score") is not None
            else f"tile={tile_id}"
        )
        ax_a.set_title(
            f"AFTER   {qid} | {a_best['video_id']} @ {float(a_best['time_s']):.2f}s | fused={float(a_best['score']):.4f} | {tile_info}",
            fontsize=8.5,
            color="#dcfce7" if changed else "#f0f4f8",
            loc="left",
            pad=6,
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", color="#ffffff", y=0.992)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.945 if rows > 4 else 0.90, bottom=0.015, wspace=0.06, hspace=0.32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[comparison] Saved {out_path} ({rows} queries)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build before/after comparison sheet.")
    parser.add_argument("--videos", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--before-diag", required=True)
    parser.add_argument("--after-diag", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--query-ids", nargs="*", default=None)
    args = parser.parse_args()
    build_comparison_sheet(
        videos_dir=Path(args.videos),
        queries_path=Path(args.queries),
        before_diag_path=Path(args.before_diag),
        after_diag_path=Path(args.after_diag),
        out_path=Path(args.out),
        query_ids=args.query_ids,
    )


if __name__ == "__main__":
    main()
