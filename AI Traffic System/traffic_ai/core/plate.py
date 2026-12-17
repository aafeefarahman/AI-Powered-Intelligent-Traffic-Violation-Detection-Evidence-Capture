"""License plate detection, preprocessing, EasyOCR + optional API fallback, and multi-frame voting."""

from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import easyocr
import numpy as np
import requests
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from core.config import load_config, resolve_device, resolve_path
from core.violation_engine import BestFrameSnapshot, compute_sharpness

TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B", "4": "A"}


@dataclass(slots=True)
class PlateReading:
    """Single-frame plate detection + OCR result."""

    plate_found: bool
    registration_number: str  # Validated plate or "Not Recognized"
    raw_ocr_text: str
    ocr_confidence: float
    plate_crop: np.ndarray | None
    plate_bbox_frame: tuple[int, int, int, int] | None
    source_frame_index: int | None = None
    api_used: bool = False
    api_latency_ms: float = 0.0


def merge_multiline_ocr(ocr_items: list[Any]) -> tuple[str, float]:
    """Sort EasyOCR detections top-to-bottom (row-clustered), left-to-right, and merge."""
    if not ocr_items:
        return "", 0.0

    parsed = []
    for bbox, text, conf in ocr_items:
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        yc = 0.5 * (min(ys) + max(ys))
        xc = 0.5 * (min(xs) + max(xs))
        h = max(1.0, max(ys) - min(ys))
        parsed.append((yc, xc, h, str(text), float(conf)))

    avg_h = sum(p[2] for p in parsed) / len(parsed)
    parsed.sort(key=lambda p: p[0])

    rows: list[list[tuple[float, float, float, str, float]]] = []
    for item in parsed:
        if not rows or abs(item[0] - rows[-1][0][0]) > 0.55 * avg_h:
            rows.append([item])
        else:
            rows[-1].append(item)

    tokens: list[str] = []
    confs: list[float] = []
    for row in rows:
        row.sort(key=lambda p: p[1])
        for _, _, _, txt, cf in row:
            cleaned = txt.strip()
            if cleaned:
                tokens.append(cleaned)
                confs.append(cf)

    if not tokens:
        return "", 0.0
    return " ".join(tokens), sum(confs) / len(confs)


def _apply_template_fixes(alnum: str, pattern: str) -> tuple[str, int] | None:
    """Apply positional letter/digit fixes matching a pattern of 'L' (letter), 'D' (digit), or literal."""
    if len(alnum) != len(pattern):
        return None
    out: list[str] = []
    edits = 0
    for ch, slot in zip(alnum, pattern):
        if slot == "L":
            if ch.isalpha():
                out.append(ch)
            elif ch in TO_LETTER:
                out.append(TO_LETTER[ch])
                edits += 1
            else:
                return None
        elif slot == "D":
            if ch.isdigit():
                out.append(ch)
            elif ch in TO_DIGIT:
                out.append(TO_DIGIT[ch])
                edits += 1
            else:
                return None
        else:
            if ch == slot:
                out.append(ch)
            else:
                fixed = TO_LETTER.get(ch, ch)
                if fixed == slot:
                    out.append(fixed)
                    edits += 1
                else:
                    return None
    return "".join(out), edits


def normalize_and_validate_plate(
    raw_text: str,
    indian_regex: str = r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$",
    bh_regex: str = r"^\d{2}BH\d{4}[A-Z]{1,2}$",
) -> str:
    """Normalize raw OCR text, apply positional fixes only where slots demand, and validate."""
    if not raw_text:
        return "Not Recognized"
    alnum = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    # Drop leading 'IND' hologram prefix if OCR prepended it on a long string
    if alnum.startswith("IND") and len(alnum) >= 11:
        alnum = alnum[3:]

    if re.match(indian_regex, alnum) or re.match(bh_regex, alnum):
        return alnum

    # Candidate Indian plate slot templates
    templates: list[str] = []
    for rto_len in (2, 1):
        for series_len in (2, 1, 3, 0):
            templates.append("LL" + ("D" * rto_len) + ("L" * series_len) + "DDDD")
    for end_len in (2, 1):
        templates.append("DDBHDDDD" + ("L" * end_len))

    best_cand: str | None = None
    best_edits = 999
    for tmpl in templates:
        res = _apply_template_fixes(alnum, tmpl)
        if res is None:
            continue
        cand, edits = res
        if edits <= 2 and (re.match(indian_regex, cand) or re.match(bh_regex, cand)):
            if edits < best_edits:
                best_edits = edits
                best_cand = cand

    return best_cand if best_cand else "Not Recognized"


class PlateRecognizer:
    """Detects plates on violating vehicle crops and reads them via EasyOCR (+ optional API fallback)."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        models_cfg = self.cfg.get("models", {})
        p_cfg = models_cfg.get("plate", {})
        o_cfg = self.cfg.get("ocr", {})

        self.device = resolve_device(models_cfg.get("device", "auto"))
        self.plate_conf = float(p_cfg.get("conf_threshold", 0.30))
        self.crop_pad = float(p_cfg.get("crop_padding_ratio", 0.10))

        self.languages = list(o_cfg.get("languages", ["en"]))
        self.min_ocr_conf = float(o_cfg.get("min_confidence", 0.45))
        self.upscale_factor = float(o_cfg.get("upscale_factor", 2.5))
        self.indian_regex = str(o_cfg.get("indian_plate_regex", r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$"))
        self.bh_regex = str(o_cfg.get("bh_plate_regex", r"^\d{2}BH\d{4}[A-Z]{1,2}$"))

        self.use_api_fallback = bool(o_cfg.get("use_plate_recognizer_fallback", False))
        self.max_api_calls_per_track = int(o_cfg.get("max_api_calls_per_track", 2))
        self.api_timeout = float(o_cfg.get("api_timeout_seconds", 8.0))
        self._api_calls_used: dict[str, int] = defaultdict(int)
        self._api_cache: dict[str, PlateReading] = {}

        cache_dir = resolve_path(models_cfg.get("cache_dir", "models"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        filename = str(p_cfg.get("filename", "plate_detector.pt"))
        local_weights = cache_dir / filename
        if not local_weights.exists():
            repo_id = str(p_cfg.get("repo_id", "Koushim/yolov8-license-plate-detection"))
            downloaded = hf_hub_download(repo_id=repo_id, filename="best.pt", local_dir=str(cache_dir))
            local_weights = Path(downloaded)

        self.plate_model = YOLO(str(local_weights))
        self._reader: easyocr.Reader | None = None

    def _get_reader(self) -> easyocr.Reader:
        if self._reader is None:
            use_gpu = self.device.startswith("cuda")
            self._reader = easyocr.Reader(self.languages, gpu=use_gpu, verbose=False)
        return self._reader

    @staticmethod
    def preprocess_plate(plate_crop: np.ndarray, upscale_factor: float = 4.0) -> list[np.ndarray]:
        """Upscale, convert to grayscale, and produce sharpened + CLAHE variants for OCR."""
        if plate_crop.size == 0:
            return []
        h, w = plate_crop.shape[:2]
        scale = max(3.0, upscale_factor)
        if max(h, w) * scale < 220:
            scale = max(scale, 220.0 / float(max(1, max(h, w))))
        up = cv2.resize(
            plate_crop,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY) if up.ndim == 3 else up
        blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
        sharp = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
        return [sharp, clahe]

    def _call_plate_recognizer_api(self, track_id: str, crop_bgr: np.ndarray) -> tuple[str, float, float]:
        """Optional Plate Recognizer API fallback, capped per track and cached (Rule 6)."""
        token = os.getenv("PLATE_RECOGNIZER_API_TOKEN", "").strip()
        if not token or not self.use_api_fallback:
            return "", 0.0, 0.0
        if self._api_calls_used[track_id] >= self.max_api_calls_per_track:
            return "", 0.0, 0.0

        ok, buf = cv2.imencode(".jpg", crop_bgr)
        if not ok:
            return "", 0.0, 0.0

        self._api_calls_used[track_id] += 1
        regions = os.getenv("PLATE_RECOGNIZER_REGIONS", "in").strip() or "in"
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                "https://api.platerecognizer.com/v1/plate-reader/",
                headers={"Authorization": f"Token {token}"},
                files={"upload": ("plate.jpg", buf.tobytes(), "image/jpeg")},
                data={"regions": regions},
                timeout=self.api_timeout,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code not in (200, 201):
                return "", 0.0, latency_ms
            results = resp.json().get("results", [])
            if not results:
                return "", 0.0, latency_ms
            top = results[0]
            return str(top.get("plate", "")).upper(), float(top.get("score", 0.0)), latency_ms
        except Exception:
            return "", 0.0, (time.perf_counter() - t0) * 1000.0

    def read_from_snapshot(self, snap: BestFrameSnapshot, track_id: str) -> PlateReading:
        """Detect plate inside the vehicle crop of a single snapshot and run OCR."""
        frame = snap.frame
        h_img, w_img = frame.shape[:2]
        bx1, by1, bx2, by2 = snap.bike_bbox
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)

        vx1 = max(0, int(round(bx1 - 0.08 * bw)))
        vy1 = max(0, int(round(by1 - 0.05 * bh)))
        vx2 = min(w_img, int(round(bx2 + 0.08 * bw)))
        vy2 = min(h_img, int(round(by2 + 0.08 * bh)))
        veh_crop = frame[vy1:vy2, vx1:vx2]
        if veh_crop.size == 0:
            return PlateReading(False, "Not Recognized", "", 0.0, None, None)

        res = self.plate_model.predict(
            source=veh_crop,
            conf=self.plate_conf,
            device=self.device,
            verbose=False,
        )
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return PlateReading(False, "Not Recognized", "", 0.0, None, None)

        boxes = res[0].boxes
        best_idx = int(boxes.conf.argmax().item())
        px1, py1, px2, py2 = [float(v) for v in boxes.xyxy[best_idx].tolist()]
        pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)

        cx1 = max(0, int(round(vx1 + px1 - pw * self.crop_pad)))
        cy1 = max(0, int(round(vy1 + py1 - ph * self.crop_pad)))
        cx2 = min(w_img, int(round(vx1 + px2 + pw * self.crop_pad)))
        cy2 = min(h_img, int(round(vy1 + py2 + ph * self.crop_pad)))
        plate_crop = frame[cy1:cy2, cx1:cx2].copy()
        if plate_crop.size == 0:
            return PlateReading(False, "Not Recognized", "", 0.0, None, None)

        variants = self.preprocess_plate(plate_crop, upscale_factor=max(3.5, self.upscale_factor))
        reader = self._get_reader()
        raw_text, ocr_conf, norm_plate = "", 0.0, "Not Recognized"
        for proc in variants:
            ocr_items = reader.readtext(
                proc,
                detail=1,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- ",
            )
            cand_raw, cand_conf = merge_multiline_ocr(ocr_items)
            cand_norm = normalize_and_validate_plate(cand_raw, self.indian_regex, self.bh_regex)
            if cand_conf < self.min_ocr_conf:
                cand_norm = "Not Recognized"
            # Prefer a valid Indian plate match; otherwise keep highest-confidence raw reading
            if cand_norm != "Not Recognized" and (norm_plate == "Not Recognized" or cand_conf > ocr_conf):
                raw_text, ocr_conf, norm_plate = cand_raw, cand_conf, cand_norm
            elif norm_plate == "Not Recognized" and cand_conf > ocr_conf:
                raw_text, ocr_conf = cand_raw, cand_conf

        api_used = False
        api_latency = 0.0
        if norm_plate == "Not Recognized" and self.use_api_fallback:
            api_raw, api_conf, api_latency = self._call_plate_recognizer_api(track_id, plate_crop)
            if api_raw:
                api_used = True
                api_norm = normalize_and_validate_plate(api_raw, self.indian_regex, self.bh_regex)
                if api_norm != "Not Recognized" and api_conf >= self.min_ocr_conf:
                    raw_text = api_raw
                    ocr_conf = api_conf
                    norm_plate = api_norm

        return PlateReading(
            plate_found=True,
            registration_number=norm_plate,
            raw_ocr_text=raw_text,
            ocr_confidence=float(ocr_conf),
            plate_crop=plate_crop,
            plate_bbox_frame=(cx1, cy1, cx2, cy2),
            source_frame_index=snap.frame_index,
            api_used=api_used,
            api_latency_ms=api_latency,
        )

    def recognize_for_track(
        self,
        track_id: str,
        snapshots: list[BestFrameSnapshot],
        max_frames: int = 5,
    ) -> PlateReading:
        """Run multi-frame plate OCR + confidence-weighted voting for a confirmed violating track."""
        if track_id in self._api_cache and self._api_cache[track_id].registration_number != "Not Recognized":
            return self._api_cache[track_id]

        readings: list[PlateReading] = []
        for snap in snapshots[:max_frames]:
            readings.append(self.read_from_snapshot(snap, track_id))

        if not readings:
            return PlateReading(False, "Not Recognized", "", 0.0, None, None)

        # Pick sharpest/largest plate crop for evidence display even if OCR failed
        plate_readings = [r for r in readings if r.plate_found and r.plate_crop is not None]
        best_crop_reading = (
            max(
                plate_readings,
                key=lambda r: (r.ocr_confidence + 0.01) * compute_sharpness(r.plate_crop) * (r.plate_crop.shape[0] * r.plate_crop.shape[1]),
            )
            if plate_readings
            else readings[0]
        )

        # Confidence-weighted voting across valid normalized readings
        vote_weights: dict[str, float] = defaultdict(float)
        vote_best_reading: dict[str, PlateReading] = {}
        for r in plate_readings:
            if r.registration_number != "Not Recognized":
                vote_weights[r.registration_number] += r.ocr_confidence
                prev = vote_best_reading.get(r.registration_number)
                if prev is None or r.ocr_confidence > prev.ocr_confidence:
                    vote_best_reading[r.registration_number] = r

        if vote_weights:
            winner = max(vote_weights.items(), key=lambda kv: kv[1])[0]
            win_r = vote_best_reading[winner]
            avg_conf = sum(r.ocr_confidence for r in plate_readings if r.registration_number == winner) / max(
                1, sum(1 for r in plate_readings if r.registration_number == winner)
            )
            final = PlateReading(
                plate_found=True,
                registration_number=winner,
                raw_ocr_text=win_r.raw_ocr_text,
                ocr_confidence=float(avg_conf),
                plate_crop=win_r.plate_crop if win_r.plate_crop is not None else best_crop_reading.plate_crop,
                plate_bbox_frame=win_r.plate_bbox_frame,
                source_frame_index=win_r.source_frame_index,
                api_used=any(r.api_used for r in readings),
                api_latency_ms=sum(r.api_latency_ms for r in readings),
            )
        else:
            final = PlateReading(
                plate_found=bool(plate_readings),
                registration_number="Not Recognized",
                raw_ocr_text=best_crop_reading.raw_ocr_text,
                ocr_confidence=float(best_crop_reading.ocr_confidence),
                plate_crop=best_crop_reading.plate_crop,
                plate_bbox_frame=best_crop_reading.plate_bbox_frame,
                source_frame_index=best_crop_reading.source_frame_index,
                api_used=any(r.api_used for r in readings),
                api_latency_ms=sum(r.api_latency_ms for r in readings),
            )

        self._api_cache[track_id] = final
        return final
