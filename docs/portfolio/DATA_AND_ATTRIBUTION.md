# Data Provenance and Attribution

## Public synthetic data

The public_sample/ directory contains synthetic tracking
observations and supporting metadata.

Reference ETL outputs are provided in public_expected_output/.

## Historical real-footage research

Historical experimental development used real tennis footage.

Rights remain with the applicable rights holders.

CourtVision does not claim ownership of third-party broadcast
footage or external computer vision models.

Access for research does not establish redistribution rights.

## Public release boundary

The public release excludes:

- Restricted tennis footage.
- Private annotations and real-footage reference positions.
- Frame-level research observations.
- Cached predictions and heatmaps.
- Model checkpoints and weights.
- Restricted third-party source code.
- Credentials and private infrastructure configuration.

Approved aggregate research results are retained.

## External computer vision research

Experimental development evaluated TrackNetV2 and WASB-based
ball-detection approaches.

Credit belongs to their respective research authors and maintainers.

External implementations, checkpoints and datasets remain
subject to their individual licenses and terms.

## Software dependencies

CourtVision uses third-party software including Python,
pandas, NumPy, OpenCV, Streamlit, Plotly, pytest,
Starlette and Uvicorn.

PyTorch and related tooling were used during experimental development.

## License

See the existing [LICENSE](../../LICENSE).

The project license does not grant rights to third-party
footage, datasets or models.

## Pending publication review

Exact upstream citations, original README credits and
third-party license obligations must be reconciled before
public repository publication.

## Research references and implementation provenance

### WASB

Tarashima, S., Haq, M. A., Wang, Y., and Tagawa, N. (2023).
Widely Applicable Strong Baseline for Sports Ball Detection
and Tracking. BMVC 2023.

- Paper: https://arxiv.org/abs/2311.05237
- Upstream implementation: https://github.com/nttcom/WASB-SBDT
- Historical upstream revision:
  923462cacdeb3353b84ddebdedb3f4b7a8553b0f
- Upstream license:
  https://github.com/nttcom/WASB-SBDT/blob/923462cacdeb3353b84ddebdedb3f4b7a8553b0f/LICENSE.md
- Model documentation:
  https://github.com/nttcom/WASB-SBDT/blob/main/MODEL_ZOO.md

The historical source audit recorded an MIT license for the
upstream WASB repository. This does not establish redistribution
rights for all checkpoints, training datasets or derivative code.

### TrackNet and TrackNetV2

Huang et al. (2019). TrackNet: A Deep Learning Network for
Tracking High-speed and Tiny Objects in Sports Applications.

- Foundational TrackNet paper: https://arxiv.org/abs/1907.03698
- Additional implementation reference:
  https://github.com/yastrebksv/TrackNet
- The historical TrackNetV2 evaluation used the implementation
  provided through the WASB-SBDT repository.

The foundational TrackNet paper is not represented as the
original TrackNetV2 publication.

TrackNetV2 derivative-source provenance and checkpoint
redistribution rights remain unresolved.

### Original computer vision pipeline

The historical original pipeline used YOLO-based detection
and supporting tracking and calibration components.

External reference implementations are not claimed as original
CourtVision work.

Exact reference-source attribution must be checked against the
original provenance records before publication.

### Distribution policy

The public repository is intended to distribute original
CourtVision code, synthetic inputs, processed synthetic outputs
and approved aggregate research.

External model weights, restricted third-party implementations
and private footage are excluded.

No upstream software license is interpreted as permission
to redistribute unrelated model checkpoints or broadcast footage.

## Public release licensing boundaries

The repository's root MIT license applies to original CourtVision
code that the author is entitled to license. It does not relicense
third-party software, research models, broadcast material or
restricted derived research assets.

### Upstream computer vision research

- WASB / WASB-SBDT: NTT Communications Corporation.
  Upstream repository: https://github.com/nttcom/WASB-SBDT
  Historical provenance records identify an MIT source-code
  license. This does not establish redistribution rights for
  every pretrained checkpoint or associated dataset.
- TrackNet and TrackNetV2: credited as upstream research
  methods. Unresolved implementation and checkpoint licensing
  must not be interpreted as permission to redistribute.
- Abdullah Tarek's Tennis Analysis project: credited as an
  early reference implementation. Reference source code is
  not granted a redistribution license by CourtVision.

Third-party dependencies retain their respective licenses.
CourtVision does not claim authorship of upstream detectors,
pretrained models or referenced research methodologies.

### Broadcast footage and restricted data

Broadcast footage remains the property of its respective
rights holders and providers, including the relevant
tournament and broadcast organizations.

The developer does not claim ownership of that footage.
Restricted demonstration access does not constitute permission
to redistribute footage through GitHub, public container
images or downloadable research bundles.

No footage, unapproved checkpoints, private annotations,
real-match tracking payloads or restricted replay assets
are intended for inclusion in the public repository.

Attribution, educational use, authentication and noncommercial
intent do not independently establish redistribution permission.

### Research interpretation

Published aggregate results document the experimental
evaluation performed. They do not establish production-grade
tracking accuracy or successful independent validation.

No new accuracy or performance claim is introduced by
the portfolio release.

## Included upstream source

The vendored WASB source and documentation retain their
original MIT license and copyright headers.

See [Third-party notices](../../THIRD_PARTY_NOTICES.md)
for upstream provenance and licensing information.

Source-code licensing does not establish redistribution
rights for pretrained checkpoints or restricted data.
