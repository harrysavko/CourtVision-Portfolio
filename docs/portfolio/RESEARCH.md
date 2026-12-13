# Computer Vision Research and Evaluation

## Research question

How can tennis-ball tracking coverage and positional reliability
be improved without introducing unreliable reconstructed observations?

The project investigated detector performance, confidence
thresholds, overlapping inference, fusion, filtering and
temporal reconstruction.

## Experimental methodology

Historical development compared alternative tracking approaches,
including TrackNetV2 and WASB-based detection.

Evaluation considered precision, recall, positional error,
coverage, persistent false detections and reconstruction behavior.

Method selection considered the reliability of observations
rather than maximizing coverage alone.

## Failure analysis

Persistent false-candidate detections can contaminate temporal
anchors and cause subsequent reconstruction to produce
plausible-looking but incorrect trajectories.

Detector observations and reconstructed observations therefore
require separate evaluation and acceptance criteria.

## Experimental selection

Experimental candidate selection does not constitute production
promotion or independent validation.

Historical method decisions and acceptance policies are retained
in the approved aggregate tables and research manifest.

## Public research artifacts

| Table | Records |
| --- | ---: |
| development_methods.csv | 5 |
| phase13_8_acceptance.csv | 15 |
| phase13_8_decisions.csv | 3 |
| phase13_8_metrics.csv | 60 |
| pool_methods.csv | 111 |
| reconstruction.csv | 8 |
| Total | 202 |

The sanitized research manifest preserves evaluation definitions,
historical findings, acceptance policies, exclusions and
research interpretation boundaries.

### Original research evidence

- [Research manifest](../../research_results/research_manifest.json)
- [Development comparisons](../../research_results/development_methods.csv)
- [Diagnostic pool comparisons](../../research_results/pool_methods.csv)
- [Reconstruction evaluation](../../research_results/reconstruction.csv)
- [Phase 13.8 metrics](../../research_results/phase13_8_metrics.csv)
- [Acceptance results](../../research_results/phase13_8_acceptance.csv)
- [Experimental decisions](../../research_results/phase13_8_decisions.csv)

The original aggregate artifacts are the source of truth for
numerical research claims and experimental decisions.

## Synthetic evaluation

The synthetic dataset provides controlled reference observations
for testing the analytical pipeline and tracking-quality behavior.

Synthetic results must not be represented as real-footage
computer vision accuracy.

## Limitations

- Historical diagnostic results are in-sample.
- Independent generalization has not been established.
- Synthetic evaluation is not real-world model validation.
- The published aggregates cannot reproduce every original experiment.
- Restricted footage, annotations and checkpoints are excluded.
- Detector accuracy and reconstruction acceptance are distinct.
- Automated software tests do not establish model accuracy.
- Commercial-scale or real-time performance has not been established.

## Future research

Independent evaluation would require a held-out dataset,
frozen experimental configurations, consistent metric definitions,
and error analysis without tuning against the final holdout.

Experimental promotion should occur only after appropriate
independent verification.
