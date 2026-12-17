# Phase 3 Gate Report — Helmet Detection & Head-Count Fusion

## Unit Tests (`pytest -v`)
- `12 passed in 9.18s` (`tests/test_smoke.py`, `tests/test_phase1.py`, `tests/test_phase2.py`, `tests/test_phase3.py`).
- Includes **`test_fused_rider_count_uses_max_and_mode_smoothing_synthetic` [SYNTHETIC TEST]** verifying the triple-riding code path (`max(person_count, head_count)` + mode smoothing + `is_triple_riding(3, threshold=2) == True`). No real triple-riding clip was available or claimed.

---

## Random Sample Evaluation (`SEED = 2026`, 24 Rider Crops)
Evaluated across `clip1.mp4`, `clip2.mp4`, and `clip3.mp4` (`stride=2`, `min_crop_size_px=24`, `conf_threshold=0.35`, no threshold tuning applied):
- **Total bound rider head crops**: `595`
- **Skipped for `< 24px`**: `0` (**`0.00%`**) — smallest sampled crop was `41x35` px (`#10 clip3 f=172`).
- **Visual Montages**:
  - 24-crop random sample: `reports/phase3_random_sample.png`
  - Head-count vs person-count disagreements: `reports/phase3_head_vs_person_disagreements.png`

### Head Crop vs Whole Bike+Rider Crop Comparison
| Metric on 24 Random Crops | `head_crop` (upper 45% + 15% pad) | `bike_rider_crop` (bike+rider union) |
|---|---|---|
| Returned `unknown` (no detection >= 0.35) | **14 / 24 (58.3%)** | **18 / 24 (75.0%)** |
| Classified (`helmet` or `no_helmet`) | **10 / 24 (41.7%)** | **6 / 24 (25.0%)** |
| On distant/mid-range CCTV riders (`clip1` + `clip3`, 18 crops) | **6 / 18 (33.3%)** detected (all 6 visually `helmet`, 0.37–0.72) | **1 / 18 (5.6%)** detected (`#4`: `helmet` 0.86) |
| On close-up merged two-rider bike (`clip2`, 6 crops) | 3 / 6 detected (`#6` `helmet` 0.79 on driver; `#17` `no_helmet` 0.92 & `#21` `no_helmet` 0.54 on pillion; `#22` `no_helmet` 0.56) | 5 / 6 detected (`#2` `no_helmet` 0.61, `#6` `no_helmet` 0.58, `#13` `helmet` 0.61, `#17` `no_helmet` 0.90, `#21` `no_helmet` 0.79, `#22` `helmet` 0.64) |

**Which works better on distant CCTV-size riders?**
- **`head_crop`** worked meaningfully better than `bike_rider_crop` on distant/mid-range CCTV riders (`6/18` vs `1/18` detected) because upscaling the tight head region preserves helmet detail that gets too small inside a full motorcycle+rider crop.
- **Honest Accuracy Warning**: Overall recall on full-frame / rear-view traffic crops is **poor** (`58.3%` `unknown` for `head_crop`, `75.0%` `unknown` for `bike_rider_crop`). The pre-trained model (`nnsohamnn/helmet-detection-yolo11`) appears less reliable on rear-facing dark helmets in dense traffic (`clip1`, `clip3`), and on close-up merged boxes (`clip2`) can fire on either the helmeted driver OR the unhelmeted pillion inside the same person box.

---

## 3 Real Disagreement Cases (`head_based_count` vs `person_based_count`)
Total disagreement frames across all 3 clips: `388`. Inspecting `reports/phase3_head_vs_person_disagreements.png`:

1. **Case D1 (`clip1.mp4 f=0 BIKE_001`): `person_count = 1` vs `head_count = 0` (`fused_smoothed = 1`)**
   - *Visual check*: 1 rider wearing a black helmet and backpack is clearly present.
   - *Which was right?* **`person_count = 1` was right**; the helmet model failed to detect the large foreground black helmet in the `bike_rider_crop`.
2. **Case D3 (`clip1.mp4 f=2 BIKE_002`): `person_count = 1` vs `head_count = 3` (`fused_smoothed = 3`)**
   - *Visual check*: `BIKE_002` actually carries **2 riders** (driver + tan-shirt pillion, both wearing helmets — `yolo11s` merged them into 1 `person` box). However, the padded `bike_rider_crop` extended up into a **background rider ahead**, creating a **3rd helmet detection** (`head_count = 3`) and inflating `fused_smoothed` to **3**!
   - *Which was right?* **True count is 2** (`person_count` undercounted by 1 due to merged riders; `head_count` overcounted by +1 due to a background helmet in the padded crop — a critical false-Triple-Riding risk in crowded scenes).
3. **Case D5 (`clip1.mp4 f=94 BIKE_007`): `person_count = 0` vs `head_count = 2` (`fused_smoothed = 2`)**
   - *Visual check*: `yolo11s` missed binding the scooter rider (`person_count = 0`), while the upward-expanded fallback `bike_rider_crop` picked up overlapping boxes on a rider/pedestrian near the top border of the crop (`head_count = 2`).
   - *Which was right?* Neither was clean (`person_count = 0` missed the scooter rider; `head_count = 2` caught background detections on the crop edge).

---

## Observed Failure Cases (No Cherry-Picking)
1. **Rear-view black helmets missed (`unknown`)**: `#4, #8, #9, #10, #11, #12, #15, #16, #18, #20, #23` in `phase3_random_sample.png` — mostly rear-facing dark helmets against dark clothing/backpacks or low resolution (`41x35` px).
2. **Merged driver + pillion ambiguity (`clip2`: `#6, #22`)**: One `person` box covers both driver (helmet) and pillion (no helmet), so `head_crop` vs `bike_rider_crop` can flip between `helmet` and `no_helmet` depending on which head fires higher confidence.
3. **Close-up torso/backpack crop (`clip2`: `#13, #24`)**: When the camera is very close, the `person` box clips below the head or centers on the backpack, yielding `unknown` on `head_crop`.
4. **Background head bleeding into `bike_rider_crop` (`clip1 D3`)**: Inflates `head_based_count` to `3` on a 2-rider scooter in dense traffic.

## Honesty Clause
- **What works**: `core/helmet.py` integrates local `yolov11s(80 epochs).pt` (`With Helmet` / `Without Helmet`), enforces `min_crop_size_px=24`, runs both `head_crop` and `bike_rider_crop`, computes `max(person_count, head_count)` with mode smoothing, and passes all 12 tests (including the synthetic triple-riding unit test).
- **What is flaky / performs poorly**: Helmet recall on rear-view CCTV traffic (`clip1`, `clip3`) is low (`58.3%` `unknown` on `head_crop` at default `conf=0.35`), and `head_based_count` on padded `bike_rider_crop` suffers from background-head contamination in crowded traffic (`D3` falsely reaching `3`). I am **stopping to report this before tuning thresholds or altering the approach**.
- **What could not be verified yet**: Real triple-riding clip (not available yet), temporal violation validation & deduplication (Phase 4), and plate OCR (Phase 5).
