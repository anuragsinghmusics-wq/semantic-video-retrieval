"""Generate Stage 4 visual verification and before/after temporal comparison contact sheet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def _load_preview(previews_dir: Path, video_id: str, frame_idx: int) -> Image.Image:
    p = previews_dir / f"{video_id}_{int(frame_idx):06d}.jpg"
    with Image.open(p) as im:
        return im.convert("RGB").copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--previews", required=True)
    parser.add_argument("--baseline-answers", required=True)
    parser.add_argument("--baseline-diag", required=True)
    parser.add_argument("--final-answers", required=True)
    parser.add_argument("--final-diag", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    previews_dir = Path(args.previews)
    base_ans = {x["id"]: x for x in json.loads(Path(args.baseline_answers).read_text(encoding="utf-8"))}
    base_diag = {x["id"]: x for x in json.loads(Path(args.baseline_diag).read_text(encoding="utf-8"))}
    fin_ans = {x["id"]: x for x in json.loads(Path(args.final_answers).read_text(encoding="utf-8"))}
    fin_diag = {x["id"]: x for x in json.loads(Path(args.final_diag).read_text(encoding="utf-8"))}

    # Top row: Q21-Q24 final answers; Bottom row: temporal/key before-vs-after (Q23, Q22, Q05, Q13)
    panels = [
        ("Q21 (Final - Spatial)", fin_ans["Q21"], fin_diag["Q21"], "#16a34a"),
        ("Q22 (Final - Before)", fin_ans["Q22"], fin_diag["Q22"], "#16a34a"),
        ("Q23 (Final - After)", fin_ans["Q23"], fin_diag["Q23"], "#16a34a"),
        ("Q24 (Final - After)", fin_ans["Q24"], fin_diag["Q24"], "#16a34a"),
        ("Q23 Baseline (WRONG order)", base_ans["Q23"], base_diag["Q23"], "#dc2626"),
        ("Q22 Baseline (Early edge)", base_ans["Q22"], base_diag["Q22"], "#d97706"),
        ("Q05 (Final - After gone)", fin_ans["Q05"], fin_diag["Q05"], "#16a34a"),
        ("Q13 (Rejected seated frame)", fin_ans["Q13"], fin_diag["Q13"], "#dc2626"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6))
    fig.suptitle(
        "Stage 4 Visual Check: Spatial & Temporal Queries (Q21-Q24) + Before/After & Failure Cases",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    for ax, (label, ans, diag, color) in zip(axes.flatten(), panels):
        top0 = diag["top_k"][0]
        im = _load_preview(previews_dir, top0["video_id"], top0["frame_idx"])
        ax.imshow(im)
        status = ans["status"]
        t_info = diag.get("temporal")
        anc_str = f" | anchor@{t_info['best_anchor_time_s']:.0f}s" if t_info else ""
        lo = diag.get("verification", {}).get("logodds")
        lo_str = f" | VLM={lo:.2f}" if lo is not None else ""
        ax.set_title(
            f"{label}\n{status}: {top0['video_id']} @ {top0['time_s']:.1f}s{anc_str}{lo_str}",
            fontsize=8.7,
            color=color,
            fontweight="bold",
            pad=5,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.03, wspace=0.08, hspace=0.25)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
