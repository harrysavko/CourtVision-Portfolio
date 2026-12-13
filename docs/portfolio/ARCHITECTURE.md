# CourtVision Technical Architecture

## Overview

CourtVision separates data processing, experimental evaluation,
interactive analytics and controlled media delivery.

The public release is independent of the restricted research
and hosted deployment environments.

## ETL workflow

1. Extract structured tracking observations, calibration
   information and shot-event metadata.
2. Validate inputs and transform observations into analytical records.
3. Apply tracking-quality handling and preserve missing-data states.
4. Generate player-level and shot-level summaries.
5. Load processed CSV files and a JSON quality report into a
   persistent output directory.

The implementation is located in src/.

Synthetic inputs and reference outputs enable deterministic
software verification.

## Dashboard layer

The Streamlit and Plotly application consumes processed data
and approved aggregate research results.

Application modules separate data access, visualization,
research presentation, replay configuration and selection behavior.

Public analytics do not require a new computer vision inference run.

## Research layer

Experimental detection, threshold selection, fusion, filtering
and reconstruction are evaluated separately from routine ETL.

Public research tables preserve aggregate results and documented
decisions without redistributing restricted observations.

## Controlled media layer

The separately controlled environment supports synchronized
analytics and video replay.

The media service supports controlled delivery of permitted
media, including HTTP byte-range handling.

Public distribution excludes the restricted media collection.

## Container boundaries

| Container | Responsibility |
| --- | --- |
| ETL | Synthetic pipeline execution and ETL/research tests |
| Application | Dashboard runtime and approved public data |
| Regression image | Isolated environment for software verification |

The application image runs as UID/GID 10001.

Dedicated Docker ignore files restrict build contexts.
The root Docker ignore policy denies files by default.

## Cloud boundary

The separately hosted Azure environment uses authenticated
HTTPS access and controlled service routing.

The public demonstration does not depend on the cloud environment.

## Architecture diagram

![CourtVision architecture](../../assets/courtvision-architecture.svg)

## Design principles

- Reproducible execution.
- Transparent data provenance.
- Explicit tracking-quality states.
- Separation of experimental evaluation and production promotion.
- Separation of public analytics and restricted research assets.
