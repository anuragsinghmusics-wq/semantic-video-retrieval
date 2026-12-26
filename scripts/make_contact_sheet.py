"""Build a labeled contact sheet of the top-retrieved frame per query."""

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


def find_video_path(videos_dir: Path, video_id: str) -> Path:
    for ext in sorted(SUPPORTED_VIDEO_EXTENSIONS):
        candidate = videos_dir / f"{video_id}{ext}"
        if candidate.exists():
            return candidate
    for p in videos_dir.iterdir():
        if p.is_file() and p.stem == video_id and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            return p
    raise FileNotFoundError(f"Video '{video_id}' not found in {videos_dir}")


def build_contact_sheet(
    videos_dir: Path,
    queries_path: Path,
    answers_path: Path,
    out_path: Path,
    save_individual_dir: Path | None = None,
) -> None:
    queries = {q["id"]: q["text"] for q in json.loads(queries_path.read_text(encoding="utf-8"))}
    answers = json.loads(answers_path.read_text(encoding="utf-8"))

    n = len(answers)
    cols = min(3, max(1, n))
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, 4.9 * rows), facecolor="#111418")
    if n == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes.flat)

    if save_individual_dir is not None:
        save_individual_dir.mkdir(parents=True, exist_ok=True)

    for ax, ans in zip(axes_list, answers):
        qid = ans["id"]
        vid = ans["video_id"]
        time_s = float(ans["time_s"])
        score = float(ans["score"])
        qtext = queries.get(qid, "")

        vpath = find_video_path(videos_dir, vid)
        img, actual_ts = extract_frame_at_time(vpath, time_s)

        if save_individual_dir is not None:
            img.save(save_individual_dir / f"{qid}_{vid}_{time_s:.2f}s.png")

        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#3a424d")
            spine.set_linewidth(1.2)

        wrapped = "\n".join(textwrap.wrap(qtext, width=54))
        ax.set_title(
            f"{qid}  |  {vid} @ {time_s:.2f}s (seek {actual_ts:.2f}s)  |  cos={score:.4f}\n{wrapped}",
            fontsize=9.5,
            color="#f0f4f8",
            pad=10,
            loc="left",
        )

    for ax in axes_list[n:]:
        ax.axis("off")

    fig.suptitle(
        "Stage 1 Baseline Contact Sheet — Top-1 Frame per Query (openai/clip-vit-base-patch32, 1.0 fps)",
        fontsize=13,
        fontweight="bold",
        color="#ffffff",
        y=0.985,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.03, wspace=0.08, hspace=0.34)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[contact_sheet] Saved {out_path} ({n} queries)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate contact sheet from Stage 1 answers.")
    parser.add_argument("--videos", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--save-frames-dir",
        default=None,
        help="Optional local folder (outside repo) to save full-res frames for inspection.",
    )
    args = parser.parse_args()
    build_contact_sheet(
        videos_dir=Path(args.videos),
        queries_path=Path(args.queries),
        answers_path=Path(args.answers),
        out_path=Path(args.out),
        save_individual_dir=Path(args.save_frames_dir) if args.save_frames_dir else None,
    )


if __name__ == "__main__":
    main()
