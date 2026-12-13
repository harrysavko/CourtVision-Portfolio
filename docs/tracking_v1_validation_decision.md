# CourtVision Tracking V1 — Validation Decision

## Decision

REJECTED FOR PRODUCTION PROMOTION.

Tracking V1 remains an experimental offline tracking algorithm.
The original ETL remains the production baseline.

## Frozen configuration

Configuration: configs/tracking_v1_frozen.json

SHA-256:
e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2

The frozen configuration must not be modified.

## Software verification

- 120 automated tests passed.
- 18 dedicated tests added during Phase 12.7.7.
- Cached parity passed for five fusion variants.
- Cached parity passed for three reconstruction stages.
- Original ETL coordinate parity passed.
- Ground-truth isolation tests passed.
- Existing staged and untracked Git changes preserved.

## Development benchmark

- Frames: 214
- Visible frames: 213
- Coverage: 85.514%
- RMSE: 3.549 px
- Maximum error: 8.793 px
- Precision at 5 px: 89.071%
- Precision at 10 px: 100%
- Incorrect predictions at 10 px: 0

## Independent validation

- Frames: 408
- Visible frames: 390
- Uncertain frames: 14
- Not-visible frames: 4
- Coverage: 81.127%
- RMSE: 354.275 px
- Maximum error: 829.504 px
- Precision at 5 px: 38.509%
- Precision at 10 px: 49.689%
- Recall at 10 px: 41.026%
- Incorrect predictions: 162

### Independent rally 001

- RMSE: 379.876 px
- Precision at 10 px: 39.924%
- Incorrect predictions: 158

### Independent rally 002

- RMSE: 204.274 px
- Precision at 10 px: 93.220%
- Incorrect predictions: 4

## Interpretation

Passing automated tests verifies specified software behavior,
not empirical tracking accuracy.

The independent accuracy results do not support production
promotion or claims of generalization.

The footage appears to originate from the same match.
Independence from detector training data is unknown.

Detection reliability and candidate selection must be
investigated before additional reconstruction development.

## Preservation policy

Preserve the frozen configuration, original ETL,
annotations, model weights, footage, cached detections,
predictions, evaluation results and unsuccessful algorithms.

Do not repeat expensive detector inference unnecessarily.

Ground truth is permitted for retrospective evaluation only.
It must never influence inference.

Once the annotated independent rallies are used to guide
algorithm development, they become diagnostic/development
data. Subsequent independent validation must use fresh,
previously untouched footage.

Tracking V1 is offline and bidirectional, not real-time.

## Next phase

Phase 12.8: cached detection failure investigation.


Recorded UTC: 2026-12-04T03:52:31.861764+00:00
