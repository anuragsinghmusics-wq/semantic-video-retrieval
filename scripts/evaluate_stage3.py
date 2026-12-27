"""Reproducible Stage 3 evaluation: Calibration vs Held-Out split + baseline comparison.

Reads outputs/stage3_vlm_scan_diag.json (plus optional synthetic check), selects the
decision threshold strictly on the named CALIBRATION subset, and evaluates separately
on the HELD-OUT portal queries (never touched during threshold selection).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.verifier import decide_status, format_answer_item

# Pre-registered split (defined prior to running verification probes).
CALIB_IDS = {"Q01", "Q02", "Q04", "Q06", "Q08", "Q09", "Q14", "Q16"}
NEG_PORTAL_IDS = {"Q14", "Q16", "Q18", "Q20"}

# Stage 2 retrieval frame-level audit for transparent query-level vs frame-level reporting:
#   Q11 retrieved V1@11s (wrong video), Q12 retrieved V3@40s (approaching, not reaching),
#   Q13 retrieved V4@0s (seated, not getting up).
STAGE2_MISALIGNED_FRAME_IDS = {"Q11", "Q12", "Q13"}


def summarize_split(items: list[dict], threshold: float, score_key: str) -> dict:
    pos = [d for d in items if d["id"] not in NEG_PORTAL_IDS]
    neg = [d for d in items if d["id"] in NEG_PORTAL_IDS]
    tp = sum(1 for d in pos if d[score_key] >= threshold)
    tn = sum(1 for d in neg if d[score_key] < threshold)
    fn = len(pos) - tp
    fp = len(neg) - tn
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / len(pos) if pos else 0.0
    spec = tn / len(neg) if neg else 0.0
    ba = 0.5 * (rec + spec) if (pos and neg) else 0.0
    return {
        "n_pos": len(pos),
        "n_neg": len(neg),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "balanced_accuracy": round(ba, 4),
    }


def calibrate_threshold(cal_items: list[dict], score_key: str, low: float, high: float, steps: int = 401) -> tuple[float, list[float]]:
    best_ba = -1.0
    best_taus: list[float] = []
    pos = [d for d in cal_items if d["id"] not in NEG_PORTAL_IDS]
    neg = [d for d in cal_items if d["id"] in NEG_PORTAL_IDS]
    for tau in np.linspace(low, high, steps):
        tp = sum(1 for d in pos if d[score_key] >= tau)
        tn = sum(1 for d in neg if d[score_key] < tau)
        ba = 0.5 * (tp / len(pos) + tn / len(neg))
        if ba > best_ba + 1e-12:
            best_ba = ba
            best_taus = [float(tau)]
        elif abs(ba - best_ba) <= 1e-12:
            best_taus.append(float(tau))
    return round(float(np.mean(best_taus)), 3), [round(min(best_taus), 3), round(max(best_taus), 3)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--answers-out", default=None)
    parser.add_argument("--report-out", default=None)
    parser.add_argument("--fixed-threshold", type=float, default=None)
    args = parser.parse_args()

    diags = json.loads(Path(args.diagnostics).read_text(encoding="utf-8"))
    records = [
        {
            "id": d["id"],
            "text": d["text"],
            "video_id": d["best"]["video_id"],
            "time_s": d["best"]["time_s"],
            "siglip_score": float(d["best"]["score"]),
            "vlm_logodds": float(d["verification"]["logodds"]),
            "verify_ms": float(d["verification"]["verify_ms"]),
        }
        for d in diags
    ]

    cal = [r for r in records if r["id"] in CALIB_IDS]
    ho = [r for r in records if r["id"] not in CALIB_IDS]

    # 1) Compare against raw SigLIP score threshold calibrated on the exact same CALIB split
    raw_tau, raw_band = calibrate_threshold(cal, "siglip_score", -0.05, 0.20, steps=501)
    # 2) Calibrate SmolVLM Yes/No log-odds threshold on CALIB only (or use provided value)
    if args.fixed_threshold is not None:
        vlm_tau, vlm_band = args.fixed_threshold, [args.fixed_threshold, args.fixed_threshold]
    else:
        vlm_tau, vlm_band = calibrate_threshold(cal, "vlm_logodds", -6.0, 4.0, steps=401)

    print("=== PER-QUERY LOG-ODDS (640x360 Q75 JPEG previews) ===")
    for r in records:
        grp = "CAL" if r["id"] in CALIB_IDS else "HO "
        gt = "NEG" if r["id"] in NEG_PORTAL_IDS else "POS"
        pred = decide_status(r["vlm_logodds"], vlm_tau)
        note = " [Stage2 misaligned frame]" if r["id"] in STAGE2_MISALIGNED_FRAME_IDS else ""
        ok = "OK  " if (pred == "FOUND") == (gt == "POS") else "MISS"
        print(
            f"  {ok} {r['id']} [{grp} {gt}] {r['video_id']}@{r['time_s']:4.1f}s "
            f"sig={r['siglip_score']:+.4f} vlm_lo={r['vlm_logodds']:+.3f} -> {pred:<9}{note}"
        )

    print(f"\nRaw SigLIP threshold (CALIB-tuned): tau={raw_tau} band={raw_band}")
    for name, grp in [("CALIB (8)", cal), ("HELD-OUT (12)", ho), ("ALL (20)", records)]:
        print(f"  {name}: {summarize_split(grp, raw_tau, 'siglip_score')}")

    print(f"\nSmolVLM-256M Yes/No log-odds threshold (CALIB-tuned): tau={vlm_tau} band={vlm_band}")
    for name, grp in [("CALIB (8)", cal), ("HELD-OUT (12)", ho), ("ALL (20)", records)]:
        print(f"  {name}: {summarize_split(grp, vlm_tau, 'vlm_logodds')}")

    # Also report evidence-frame-level accuracy (separating Stage 2 retrieval misses from Stage 3 rejection errors)
    ho_aligned = [r for r in ho if r["id"] not in STAGE2_MISALIGNED_FRAME_IDS]
    print(f"  HELD-OUT aligned frames only (7 POS + 2 NEG): {summarize_split(ho_aligned, vlm_tau, 'vlm_logodds')}")

    if args.answers_out:
        answers = [
            format_answer_item(
                query_id=r["id"],
                status=decide_status(r["vlm_logodds"], vlm_tau),
                video_id=r["video_id"],
                time_s=r["time_s"],
                score=r["siglip_score"],
            )
            for r in records
        ]
        Path(args.answers_out).write_text(json.dumps(answers, indent=2), encoding="utf-8")
        print(f"\n[eval] Wrote {args.answers_out}")

    if args.report_out:
        report = {
            "calibration_ids": sorted(CALIB_IDS),
            "held_out_ids": sorted(r["id"] for r in ho),
            "neg_ground_truth_ids": sorted(NEG_PORTAL_IDS),
            "stage2_misaligned_frame_ids": sorted(STAGE2_MISALIGNED_FRAME_IDS),
            "baseline_no_rejection": {
                "all_20": summarize_split(records, -1e9, "siglip_score"),
            },
            "raw_siglip_threshold": {
                "threshold": raw_tau,
                "optimal_band": raw_band,
                "calib": summarize_split(cal, raw_tau, "siglip_score"),
                "held_out": summarize_split(ho, raw_tau, "siglip_score"),
                "all_20": summarize_split(records, raw_tau, "siglip_score"),
            },
            "smolvlm_yesno_logodds": {
                "threshold": vlm_tau,
                "optimal_band": vlm_band,
                "calib": summarize_split(cal, vlm_tau, "vlm_logodds"),
                "held_out": summarize_split(ho, vlm_tau, "vlm_logodds"),
                "held_out_aligned_evidence_only": summarize_split(ho_aligned, vlm_tau, "vlm_logodds"),
                "all_20": summarize_split(records, vlm_tau, "vlm_logodds"),
            },
            "per_query": records,
        }
        Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[eval] Wrote {args.report_out}")


if __name__ == "__main__":
    main()
