# CourtVision

### Tennis Analytics and Computer Vision Research Platform

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![Azure](https://img.shields.io/badge/Azure-Cloud_Deployment-0078D4)
![Tests](https://img.shields.io/badge/Verified_Tests-214_passing-238636)

CourtVision is an end-to-end sports analytics platform combining
data engineering, computer vision experimentation, quantitative
evaluation, interactive visualization, and cloud deployment.

Originally developed as a containerized ETL pipeline, CourtVision
expanded into an investigation of how noisy tracking observations
can be transformed into interpretable tennis analytics.

The project emphasizes reproducibility, transparent data-quality
reporting, and defensible experimental evaluation.

## Flagship application

**[Launch CourtVision on Microsoft Azure](https://courtvision.northcentralus.cloudapp.azure.com/)**

CourtVision's flagship application is a secured, cloud-hosted tennis
analytics platform integrating synchronized research replay,
experimental computer vision outputs, interactive analytics and
data engineering infrastructure.

The deployed application uses HTTPS, authentication and protected
media delivery. Demonstration access is restricted and may be
arranged separately.

The public repository does not distribute restricted broadcast
footage, private replay payloads, credentials or unapproved model
checkpoints.

Hosted visual acceptance, media security verification and runtime
resource verification were completed before portfolio release.

## Project highlights

| Area | Implementation |
| --- | --- |
| Data engineering | Modular extraction, transformation, validation and persistent loading |
| Computer vision | Experimental ball detection and tracking-error analysis |
| Quantitative evaluation | Detector comparison, confidence thresholds, fusion and reconstruction |
| Interactive analytics | Streamlit and Plotly visualizations |
| Replay | Synchronized analytics and video in the controlled deployment |
| Infrastructure | Docker containers and authenticated Azure deployment |
| Verification | 214 passing tests across three separately executed suites |

## System architecture

![CourtVision architecture](assets/courtvision-architecture.svg)

The public repository provides synthetic analytics and approved
aggregate research without requiring private media, credentials,
or model checkpoints.

See [technical architecture](docs/portfolio/ARCHITECTURE.md).

## Data engineering

- Extract structured tracking observations and supporting metadata.
- Validate and transform observations into analytical records.
- Distinguish observed, reconstructed, rejected and missing values.
- Generate player summaries, shot statistics and quality reports.
- Persist transformed outputs outside the ETL container.

## Interactive analytics

- Ball and player tracking visualization.
- Player movement and shot statistics.
- Data-quality reporting and tracking diagnostics.
- Experimental research comparisons and methodology.
- Synchronized replay in the separately controlled environment.

## Computer vision research

Experimental development investigated TrackNetV2 and WASB-based
ball detection, overlapping inference, confidence thresholds,
filtering and temporal reconstruction.

Research decisions considered both tracking coverage and positional
accuracy, including the effects of unreliable temporal anchors.

Experimental candidates were evaluated separately from the
production preprocessing baseline.

The public research release contains six aggregate tables,
202 records, and a sanitized research manifest.

Historical diagnostic results are in-sample and do not establish
independent generalization or production tracking accuracy.

See [research methods and limitations](docs/portfolio/RESEARCH.md).

## Quick start

### Prerequisites

Docker with a running local Docker engine.

The synthetic ETL sample requires no cloud credentials or
private research assets.

### 1. Build the ETL image

    docker build -f Dockerfile -t courtvision-etl:local .

### 2. Execute the sample pipeline

    mkdir -p output
    docker run --rm --network none -v "$PWD/output:/app/output" courtvision-etl:local

Outputs remain available in the host output directory after
the container exits.

| Output | Description |
| --- | --- |
| ball_tracking.csv | Processed ball-tracking records |
| player_tracking.csv | Processed player-tracking records |
| player_summary.csv | Aggregated player statistics |
| shot_statistics.csv | Shot-level analytical results |
| data_quality.json | Data-quality diagnostics |

Reference results are available in public_expected_output/.

### 3. Run the automated ETL and research tests

    docker run --rm --network none --entrypoint python courtvision-etl:local -m pytest tests -q -p no:cacheprovider

## Software verification

Release-candidate verification on December 13, 2026:

| Test suite | Passed |
| --- | ---: |
| ETL and research | 120 |
| Dashboard | 88 |
| Media service | 6 |
| Total | 214 |

Three expected skips and 23 passing subtests were recorded
separately.

Fresh Docker builds, deterministic output parity, research
fingerprint verification, non-root execution and the dashboard
server health check also passed.

Automated software tests are not a measure of model accuracy.

See [release verification](docs/portfolio/RELEASE_VERIFICATION.md)
and [reproducibility](docs/portfolio/REPRODUCIBILITY.md).

## Repository structure

    courtvision/
    |-- assets/
    |-- configs/
    |-- dashboard/
    |-- deployment/
    |-- docs/
    |-- experiments/
    |-- public_sample/
    |-- public_expected_output/
    |-- research_results/
    |-- scripts/
    |-- src/
    |-- tests/
    |-- Dockerfile
    |-- Dockerfile.deployment
    |-- courtvision_start.py

## Technology stack

Python, pandas, NumPy, OpenCV, Streamlit, Plotly, pytest,
Docker, Azure, Starlette and Uvicorn.

PyTorch and external computer vision models were used in
experimental development.

## Deployment

A separately controlled CourtVision deployment was hosted on
Microsoft Azure with HTTPS, authentication, container isolation
and controlled media access.

Local reproduction does not depend on the hosted service.

Further documentation:

- [Azure deployment architecture](docs/portfolio/DEPLOYMENT.md)
- [Security and release isolation](docs/portfolio/SECURITY.md)

- [Development history](docs/portfolio/DEVELOPMENT_LOG.md)

## Data and research limitations

The public demonstration uses synthetic data. Historical
real-footage research is represented by approved aggregates.

Restricted footage, annotations, frame-level research artifacts,
cached predictions and model checkpoints are excluded.

See [data provenance and attribution](docs/portfolio/DATA_AND_ATTRIBUTION.md).

## Author

Harrison Savko

Student engineering and research project originating in
DS2022 at the University of Virginia.

## License

See the included [LICENSE](LICENSE).

Third-party models, libraries, data and footage remain subject
to their respective rights and licenses.

## Portfolio documentation

- [System architecture](docs/portfolio/ARCHITECTURE.md)
- [Research methodology and limitations](docs/portfolio/RESEARCH.md)
- [Cloud deployment](docs/portfolio/DEPLOYMENT.md)
- [Security design](docs/portfolio/SECURITY.md)
- [Data attribution and licensing](docs/portfolio/DATA_AND_ATTRIBUTION.md)
- [Development history](docs/portfolio/DEVELOPMENT_LOG.md)
- [Release verification](docs/portfolio/RELEASE_VERIFICATION.md)
- [Reproducibility](docs/portfolio/REPRODUCIBILITY.md)

The included synthetic sample is a deterministic ETL fixture
for independent execution and testing. It is not evidence
of real-world detector accuracy or a substitute for the
authenticated hosted application.
