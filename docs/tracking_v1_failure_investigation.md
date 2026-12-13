# CourtVision Tracking V1 Failure Investigation

## Phase 12.8

Status: Diagnostic investigation completed.

Tracking V1 remains rejected for production.
The original ETL remains the production baseline.

## Software verification

- 120 automated tests passed.
- Frozen configuration fingerprint unchanged.
- Frozen temporal replay passed for both diagnostic rallies.
- Existing prediction fingerprints verified.

## Candidate availability

- Evaluated frames: 408
- Visible frames: 390
- Cached candidate boxes: 1659
- Correct visible candidate rows: 597
- Incorrect visible candidate rows: 1017
- Visible frames with a correct cached candidate: 222
- Candidate oracle recall at 10 px: 56.923%
- Tracking V1 recall at 10 px: 41.026%
- Visible frames without a correct candidate: 168

## Final prediction failures

- Correct predictions: 160
- Incorrect predictions: 162
- Incorrect with correct alternative: 51
- Incorrect without correct alternative: 111
- Missing with correct alternative: 12
- Missing without correct alternative: 56

## Persistent false detections

Eleven persistent false-candidate clusters were identified.

159 of 162 incorrect final predictions occurred near
persistent false-detection clusters (98.148%).

Rally 001:
- Dominant cluster: approximately (856.341, 792.080)
- False candidates in all 293 visible frames
- 155 incorrect final predictions near the cluster
- Visual inspection indicates a white baseline center mark

Rally 002:
- Dominant cluster: approximately (425.423, 159.729)
- False candidates in 76 visible frames
- Four incorrect final predictions near the cluster
- Visual inspection indicates a stationary background
  feature above the advertising board

Other suspected false objects include court surface
blemishes, court lines and courtside fixtures.

Some object identities remain visually uncertain.

## Frozen motion anchors

- Total anchors: 308
- Correct anchors: 145
- Incorrect anchors: 155
- Unscored anchors: 8
- Incorrect anchors with correct alternatives: 50

Primary anchors:
- Correct: 125
- Incorrect: 155
- Unscored: 8

Fallback anchors:
- Correct: 20
- Incorrect: 0

## Temporal recovery

- Selected visible recoveries: 26
- Correct recoveries: 17
- Incorrect recoveries: 9

All 17 recoveries using two correct anchors were correct.

All nine recoveries using two incorrect anchors
were incorrect.

Ten rejected detector-pass/frame opportunities had
correct candidates available.

These findings support improving anchor selection
before replacing the temporal recovery method.

## Conclusions

1. Persistent background detections dominate the
   observed Tracking V1 errors.
2. Low-confidence primary selection is unreliable.
3. Primary-first fusion blocks correct alternatives.
4. Incorrect frozen anchors contaminate temporal recovery.
5. Reconstruction cannot reliably repair systematically
   incorrect observations.
6. Existing cached detections have limited oracle recall.
7. Better detection models should also be investigated.

## Alternative approaches

Immediate:
- Automatic stationary-background suppression.
- Conservative confidence-based anchor selection.
- Multi-resolution candidate association.
- Accuracy-first abstention.

Future detector benchmarks:
- TrackNet
- WASB
- TrackNetV2

References:
https://arxiv.org/abs/1907.03698
https://github.com/yastrebksv/TrackNet
https://github.com/nttcom/WASB-SBDT
https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md

External model compatibility and licensing remain
subject to verification before integration.

## Experimental policy

Never hardcode discovered false-cluster coordinates
into inference.

Background suppression must operate on unlabeled
candidate histories.

Preserve Tracking V1 and all previous experimental
results, annotations, datasets, footage and weights.

Both formerly independent rallies are now diagnostic
development data.

Any future independent validation must use fresh
untouched footage, preferably from different matches,
courts and camera conditions.

Ground truth must never be used as an inference input.

Do not claim generalization or real-time operation.

## Next phase

Phase 13: Detection V2 experimentation.

Begin with isolated automatic background suppression
using existing cached candidate boxes.

No new reconstruction algorithms are required.
