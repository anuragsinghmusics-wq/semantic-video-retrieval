"""Summarize retrieval diagnostics and plot similarity score timelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def print_summary(diagnostics_path: Path) -> None:
    diags = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    for d in diags:
        best = d["best"]
        stats = d["score_stats"]
        print(f"\n=== {d['id']}: {d['text']} ===")
        print(
            f"  BEST: {best['video_id']} @ {best['time_s']:.3f}s | "
            f"cos={best['score']:.4f} | top1-top2 margin={d['margin_top1_top2']:.4f}"
        )
        print(
            f"  DIST: min={stats['min']:.4f} mean={stats['mean']:.4f} "
            f"std={stats['std']:.4f} max={stats['max']:.4f}"
        )
        pv = ", ".join(
            f"{vid}: {info['score']:.4f} @ {info['time_s']:.2f}s"
            for vid, info in sorted(d["per_video_best"].items())
        )
        print(f"  PER-VIDEO BEST: {pv}")
        for hit in d["top_k"]:
            print(
                f"    #{hit['rank']}: {hit['video_id']} @ {hit['time_s']:.3f}s "
                f"(frame {hit['frame_idx']}) -> cos={hit['score']:.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Print Stage 1 retrieval diagnostics.")
    parser.add_argument("--diagnostics", required=True)
    args = parser.parse_args()
    print_summary(Path(args.diagnostics))


if __name__ == "__main__":
    main()
