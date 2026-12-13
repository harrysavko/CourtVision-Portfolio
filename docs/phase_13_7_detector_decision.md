# Phase 13.7 — Detector development decision

Status: Complete
Date: 2026-12-04

## Selected experimental detector

WASB overlapping temporal windows:
- Window length: 3
- Stride: 1
- Pixelwise maximum probability fusion
- Strict threshold > 0.50
- Original connected-component decoder
- Maximum heatmap mass selection

## Diagnostic results

- Correct observations: 323
- Confirmed false observations: 11
- Confirmed precision: 96.707%
- Recall: 82.821%
- F1: 89.227%
- RMSE: 4.493 px
- Maximum error: 14.408 px
- Candidate oracle recall: 82.821%

The 85% candidate oracle recall target remains unmet.

## Alternative configuration

Maximum fusion at threshold 0.30:
- Correct observations: 332
- Confirmed precision: 96.793%
- Recall: 85.128%
- RMSE: 6.846 px
- Maximum error: 90.988 px
- Candidate oracle recall: 85.385%

This configuration meets all four pooled provisional targets,
but has substantial tail localization error and fails precision
and RMSE targets on rally 002.

Retain Maximum 0.30 as a higher-recall experimental challenger.
Retain original nonoverlapping WASB 0.30 as the reference control.

## Decision rationale

Prefer Maximum 0.50 for initial trajectory reconstruction
experiments because large localization errors can corrupt
reconstructed trajectories.

Maximum 0.50 is not uniformly superior. It loses four previously
correct baseline observations, adds fifteen, and has one more
confirmed false observation than original WASB 0.30.

Both rallies are diagnostic development data.
Fresh independent validation remains mandatory.

## Rejected or deferred approaches

- Tracking V1 production promotion
- TrackNetV2 fusion
- Additional YOLO experiments
- Cached Recovery V1
- Simple temporal residual rejection
- Unrestricted low-threshold decoding

## Next phase

Phase 13.8: gap-aware preprocessing and trajectory reconstruction.

Keep observed, reconstructed, rejected and missing coordinates
distinguishable. Never access ground truth during inference.

Original ETL remains the production baseline.
No production promotion, commits or pushes authorized.
