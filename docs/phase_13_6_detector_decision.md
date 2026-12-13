# Phase 13.6 — Detector comparison and development decision

Status: Complete
Date: 2026-12-04

## Dataset

408 diagnostic frames across two rallies:
- 390 visible
- 14 uncertain
- 4 not visible

These rallies are no longer untouched validation data.

## WASB 0.30

- Correct detections: 312
- Missing visible detections: 69
- Incorrect visible detections: 9
- Confirmed precision: 96.894%
- Recall: 80.000%
- RMSE: 4.716 px

## Failure classification

Of 78 visible-frame failures:
- 22 have a correct selected prediction at another threshold.
- 11 have a correct candidate but no correct selected prediction.
- 45 have no correct candidate at any tested threshold.

Cross-threshold selected oracle recall: 85.641%.
Cross-threshold candidate oracle recall: 88.462%.

These are retrospective oracle results, not achievable performance claims.

## Detector complementarity

WASB 0.30 versus TrackNetV2 0.50:
- Both correct: 263
- WASB only: 49
- TrackNetV2 only: 4
- Neither correct: 74

TrackNetV2 recovers zero missing WASB observations at these thresholds.
Three of its four unique correct detections are already recoverable
from other WASB threshold caches.

The six historical baseline methods collectively recover 10
WASB 0.30 failures.

## Decision

Prioritize WASB cached-candidate recovery and temporal consistency.
Defer TrackNetV2 fusion and additional YOLO inference.

WASB 0.30 remains an experimental development baseline.
Original ETL remains the production baseline.
Fresh independent validation is required before promotion.

Third-party checkpoint redistribution and commercial rights remain
unverified. TrackNetV2 historical source licensing remains unresolved.

## Preserved results

output/independent_validation/detector_complementarity_round_001/
output/independent_validation/detector_failure_comparison_round_002/

Both output directories passed fingerprint verification.

The unsuccessful baseline comparison V1 script is preserved.
V2 corrected the baseline schema to include all six historical methods.

No neural inference, dependency installation, Docker execution,
Git commit or Git push was performed during Phase 13.6.
