# Reproducibility and Testing

## Public execution

The public distribution supports synthetic ETL execution,
interactive analytics, aggregate research presentation and
automated software regression testing.

It does not reproduce every restricted historical experiment.

## Build and run ETL

Execute from the repository root.

    docker build -f Dockerfile -t courtvision-etl:local .
    mkdir -p output
    docker run --rm --network none -v "$PWD/output:/app/output" courtvision-etl:local

Compare the generated files against public_expected_output/.

CSV comparison preserves field values and ordering.
JSON comparison uses parsed values rather than formatting alone.

## Containerized ETL tests

    docker run --rm --network none --entrypoint python courtvision-etl:local -m pytest tests -q -p no:cacheprovider

## Full regression environment

The verified release regression image used Python 3.11 and
the dependencies declared in requirements-etl.txt,
requirements-deployment.txt and requirements-dashboard-test.txt.

An equivalent local development setup can be attempted with:

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-etl.txt -r requirements-dashboard-test.txt
    python -m pip check

Run the three suites separately:

    python -m pytest tests -q -p no:cacheprovider
    python -m pytest dashboard/tests -q -p no:cacheprovider
    python -m pytest deployment/test_replay_service.py -q -p no:cacheprovider

| Suite | Verified release baseline |
| --- | --- |
| ETL and research | 120 passed |
| Dashboard | 88 passed, 3 skipped, 23 subtests passed |
| Media service | 6 passed |

The baseline was verified inside Docker. The equivalent
host environment is not independently verified by that result.

## Public dashboard

Follow the [README](../../README.md) build and launch commands.

## Research reproducibility

The research manifest documents the historical evaluation scope.

File fingerprints establish artifact integrity, not independent
reproduction of the original experiments.

## Verification boundaries

Image construction and dependency installation may require
network access.

The successful ETL sample execution and regression verification
used network-disabled containers.

## Optional local fallback interface

These instructions are retained for technical reproducibility.
They do not recreate the restricted Azure demonstration and
are not the flagship application showcase.

### 4. Build the dashboard image

    docker build -f Dockerfile.deployment -t courtvision-app:local .

### 5. Launch the public dashboard

    docker run --rm -p 127.0.0.1:8502:8501 --entrypoint python courtvision-app:local -m streamlit run dashboard/app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true --browser.gatherUsageStats=false

Open http://localhost:8502.

The application image contains the synthetic sample, analytical
reference outputs and approved aggregate research.

No private media mounts are supplied by this command.

The updated public application includes synchronized browser-side
schematic playback. Server startup and automated software checks
passed; full interactive browser verification is a separate check.

## Packaging and dependency environments

The documented Docker ETL workflow is the verified public
reproducibility path. Its dependencies are declared separately
in `requirements-etl.txt`.

Dashboard and media-service dependencies are declared in
`requirements-deployment.txt` and the corresponding test
requirements.

The historical `pyproject.toml` and `uv.lock` retain the broader
development dependency environment, including computer vision
and machine learning libraries used during development.

The public ETL sample does not require downloading pretrained
models, configuring Azure credentials or accessing private
research assets.

See `.env.example` for a credential-free reference to application
configuration names. The hosted environment and its protected
runtime assets are not reproduced by that template.
