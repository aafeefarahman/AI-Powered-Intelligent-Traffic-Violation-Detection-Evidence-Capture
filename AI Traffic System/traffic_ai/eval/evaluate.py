"""Evaluation script comparing DB system violation events against a human-labeled ground_truth.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db.crud import list_violations  # noqa: E402
from db.database import get_db_session  # noqa: E402
from db.init_db import init_database  # noqa: E402


def _print_missing_gt_instructions(gt_path: Path, template_path: Path) -> None:
    print(f"[MISSING GROUND TRUTH] File not found: {gt_path}")
    print("To compute precision, recall, F1, ID-switch estimate, and OCR accuracy:")
    print(f"  1. Copy template: {template_path} -> {gt_path}")
    print("  2. Fill in one row per real ground-truth violation with columns:")
    print("     source_video,camera_id,violation_type,video_timestamp_sec,registration_number,vehicle_notes")
    print("  3. Re-run: python -m eval.evaluate --ground-truth eval/ground_truth.csv")
    print("\n--- Measured System DB Summary (no ground-truth precision/recall fabricated) ---")


def evaluate(
    gt_path: Path,
    time_tolerance_sec: float = 4.0,
    measured_fps: float | None = None,
) -> dict[str, Any]:
    init_database()
    with get_db_session() as session:
        sys_events = list_violations(session, include_smoke_test=False)

    total_sys = len(sys_events)
    unreadable_cnt = sum(1 for v in sys_events if (v.registration_number or "Not Recognized") == "Not Recognized")
    plate_detected_cnt = sum(1 for v in sys_events if v.evidence and v.evidence.plate_crop_path)
    unreadable_pct = (100.0 * unreadable_cnt / total_sys) if total_sys else 0.0
    plate_det_rate = (100.0 * plate_detected_cnt / total_sys) if total_sys else 0.0

    # API latency from evidence metadata if recorded
    api_latencies: list[float] = []
    for v in sys_events:
        if v.evidence and v.evidence.metadata_json:
            try:
                meta = json.loads(v.evidence.metadata_json)
                if meta.get("api_latency_ms"):
                    api_latencies.append(float(meta["api_latency_ms"]))
            except Exception:
                pass
    avg_api_latency = (sum(api_latencies) / len(api_latencies)) if api_latencies else 0.0

    template_path = PROJECT_ROOT / "eval" / "ground_truth_template.csv"
    if not gt_path.exists():
        _print_missing_gt_instructions(gt_path, template_path)
        print(f"Total system events:   {total_sys}")
        print(f"Plate detection rate:  {plate_detected_cnt}/{total_sys} ({plate_det_rate:.1f}%)")
        print(f"Unreadable plates:     {unreadable_cnt}/{total_sys} ({unreadable_pct:.1f}%)")
        print(f"Processing FPS:        {f'{measured_fps:.2f}' if measured_fps is not None else 'N/A (pass --fps)'}")
        print(f"Average API latency:   {avg_api_latency:.2f} ms (local OCR only when 0.00)")
        return {
            "ground_truth_present": False,
            "total_system_events": total_sys,
            "plate_detection_rate_pct": plate_det_rate,
            "unreadable_pct": unreadable_pct,
            "processing_fps": measured_fps,
            "avg_api_latency_ms": avg_api_latency,
        }

    with gt_path.open("r", encoding="utf-8") as f:
        gt_rows = [row for row in csv.DictReader(f) if row.get("source_video")]

    matched_sys_ids: set[str] = set()
    tp = 0
    ocr_eval_total = 0
    ocr_correct = 0
    tracks_per_gt: list[int] = []

    for gt in gt_rows:
        gt_vid = gt["source_video"].strip()
        gt_type = gt["violation_type"].strip()
        gt_sec = float(gt["video_timestamp_sec"])
        gt_reg = gt.get("registration_number", "").strip().upper()

        candidates = [
            v
            for v in sys_events
            if v.source_video == gt_vid
            and v.violation_type == gt_type
            and abs(v.video_timestamp_sec - gt_sec) <= time_tolerance_sec
        ]
        tracks_per_gt.append(len({c.track_id for c in candidates}))
        unmatched = [c for c in candidates if c.event_id not in matched_sys_ids]
        if unmatched:
            best = min(unmatched, key=lambda c: abs(c.video_timestamp_sec - gt_sec))
            matched_sys_ids.add(best.event_id)
            tp += 1
            if gt_reg and gt_reg != "NOT RECOGNIZED":
                ocr_eval_total += 1
                if best.registration_number.strip().upper() == gt_reg:
                    ocr_correct += 1

    fp = total_sys - tp
    fn = max(0, len(gt_rows) - tp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    id_switch_est = sum(max(0, cnt - 1) for cnt in tracks_per_gt)
    ocr_acc = (100.0 * ocr_correct / ocr_eval_total) if ocr_eval_total > 0 else None

    print(f"Ground truth rows:     {len(gt_rows)}")
    print(f"System events:         {total_sys}")
    print(f"TP / FP / FN:          {tp} / {fp} / {fn}")
    print(f"Precision / Recall/F1: {precision:.3f} / {recall:.3f} / {f1:.3f}")
    print(f"ID-switch estimate:    {id_switch_est}")
    print(f"Plate detection rate:  {plate_detected_cnt}/{total_sys} ({plate_det_rate:.1f}%)")
    print(f"OCR accuracy:          {f'{ocr_acc:.1f}% ({ocr_correct}/{ocr_eval_total})' if ocr_acc is not None else 'N/A (no readable GT plates)'}")
    print(f"Unreadable %:          {unreadable_pct:.1f}% ({unreadable_cnt}/{total_sys})")
    print(f"Processing FPS:        {f'{measured_fps:.2f}' if measured_fps is not None else 'N/A'}")
    print(f"Average API latency:   {avg_api_latency:.2f} ms")

    return {
        "ground_truth_present": True,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "id_switch_estimate": id_switch_est,
        "plate_detection_rate_pct": plate_det_rate,
        "ocr_accuracy_pct": ocr_acc,
        "unreadable_pct": unreadable_pct,
        "processing_fps": measured_fps,
        "avg_api_latency_ms": avg_api_latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate traffic_ai events against ground_truth.csv")
    parser.add_argument("--ground-truth", default="eval/ground_truth.csv", help="Path to ground truth CSV")
    parser.add_argument("--tolerance", type=float, default=4.0, help="Timestamp match tolerance in seconds")
    parser.add_argument("--fps", type=float, default=None, help="Measured processing FPS to include")
    args = parser.parse_args()

    gt_p = Path(args.ground_truth)
    if not gt_p.is_absolute():
        gt_p = PROJECT_ROOT / gt_p
    evaluate(gt_p, time_tolerance_sec=args.tolerance, measured_fps=args.fps)


if __name__ == "__main__":
    main()
