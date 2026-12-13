# CourtVision Dashboard

An interactive Streamlit dashboard for exploring the outputs of the
CourtVision ETL pipeline: player movement, ball tracking, candidate
shot statistics and data quality.

> **Synthetic demo data by default.** The dashboard always includes
> `public_expected_output/`, the reference outputs produced from the
> simulated rally in `public_sample/`. The figures show how the ETL
> behaves. They are not real match results or measures of computer
> vision model accuracy. Private real-world datasets can be added
> locally (see [Private local datasets](#private-local-datasets)). They
> never become part of the repository or a public deployment.

## Sections

| Section | Contents |
|---|---|
| Match Overview | Rally duration, candidate shots, player comparison, distance, speeds, tracking coverage |
| Player Analytics | Regulation court, per-player positioning heatmaps, movement trails, speed over time, comparison metrics |
| Shot Analytics | Estimated projected shot speeds, shot attribution, shot timeline, per-shot tracking coverage, and the reason for every missing estimate or attribution |
| Rally Replay | Frame slider and playback with players on the court (meters) and the ball in image coordinates (pixels) |
| Data Quality | Raw vs processed coverage, and every ball position classed as observed, interpolated, rejected → interpolated, rejected or missing |

Every section works with whichever dataset is selected in the sidebar.
Values the ETL could not compute are shown as gaps or "—" and are never
filled in. ETL thresholds (for example the 70 % coverage minimum for a
speed estimate) are quoted only when the dataset's recorded
`transform.py` version is known.

## Run locally

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The dashboard dependencies are kept apart from the ETL dependencies
(`requirements-etl.txt`). Installing them does not affect the
containerized pipeline.

Sections and datasets can be linked directly, for example
`http://localhost:8501/?page=shot-analytics` or
`http://localhost:8501/?dataset=original&page=data-quality`. A link to a
dataset that is not available on the machine falls back to the synthetic
demo.

## Private local datasets

Real-world tracking derived from broadcast footage stays on your machine,
in `dashboard/local_data/`. That folder is gitignored. Each dataset is a
subfolder that holds the five ETL output files, an optional
`court_calibration.json`, and a `dataset.json` manifest. The manifest
records the provenance, frame size, ETL version and a SHA-256 checksum for
every file.

Import a dataset with the bundled importer. It only reads from the source
folder:

```bash
python dashboard/import_dataset.py \
    --source ../courtvision/output/original \
    --calibration ../courtvision/data/court_calibration.json \
    --metadata ../courtvision/data/sample_tracking.json \
    --etl-transform ../courtvision/src/transform.py \
    --id original --label "Real broadcast rally"
```

The importer:

- checks schemas, match IDs, frame counts, coordinate ranges and the
  quality report before copying anything;
- copies only the ETL outputs and the calibration, never video, model
  weights, cached heatmaps, annotations or research code;
- records the SHA-256 of the `transform.py` that produced the data, so the
  dashboard can check it against this repository's ETL.

Every time the dashboard loads a dataset, it re-verifies the checksums and
consistency checks. The results appear in the sidebar under **Dataset
details**, and any failure is shown as a warning.

Imported datasets appear in the sidebar's dataset selector. When none are
present, which is always the case on a public deployment, the dashboard
shows only the synthetic demo. To read datasets from another folder, set
`COURTVISION_LOCAL_DATA_DIR`.

## Deploy to Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create a new app and set **Main file path** to `dashboard/app.py`.
3. Deploy.

Community Cloud looks for a dependency file next to the entrypoint
before it looks at the repository root. It therefore installs
`dashboard/requirements.txt` and ignores the ETL's root `uv.lock` and
`pyproject.toml`. The theme in `.streamlit/config.toml` is read from the
repository root, which is where Community Cloud requires it when the
entrypoint is in a subdirectory.

All data paths are resolved relative to `dashboard/app.py`, so the app
works no matter which directory it is launched from. Because
`dashboard/local_data/` is gitignored, a deployment from GitHub contains
only the synthetic dataset.

## Using other ETL output (optional)

```bash
COURTVISION_DATA_DIR=docker_output streamlit run dashboard/app.py
```

This adds a "Custom folder" entry to the dataset selector. The folder must
contain the five files written by the pipeline. To draw the court outline
in the camera view for that dataset, set `COURTVISION_CALIBRATION` to its
`court_calibration.json`. Prefer the importer when you want the provenance
recorded.

## Tests

```bash
pip install pytest
python -m pytest dashboard/tests -q
```

- `test_data_layer.py` covers loading, validation, ball-state
  classification and the importer. It needs only pandas.
- `test_app.py` renders every page with Streamlit's `AppTest`. It checks
  that each chart's values match the selected dataset's files and that the
  public mode works without local data.

Tests that need a private dataset skip themselves when it is absent. These
tests are separate from the ETL's `tests/`.

## Interpreting the numbers

- **Shot speeds are estimates.** The ball's pixel positions at
  consecutive candidate shot frames are projected onto the court plane
  with the homography. The ground distance between them is then divided
  by the time between the frames. This ignores ball height, bounce and
  curved flight. No dataset here contains verified ball speeds.
- **Court and image coordinates are never mixed.** Players are shown in
  court meters. The ball is shown only in image pixels, because a planar
  homography cannot recover an airborne ball's position.
- **Coverage is not accuracy.** Interpolated ball positions are
  estimates, and higher coverage does not imply more accurate positions.
  The dashboard does not report reconstruction accuracy.
- **Real data is detector output.** In the real dataset, ball and player
  positions are computer vision detections and ETL estimates, not ground
  truth.
