import json
from pathlib import Path


def load_results(ball, players, shots, summary, quality,
                 output_dir="output"):
    """Save transformed tennis analytics to persistent files."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "ball_tracking.csv": ball,
        "player_tracking.csv": players,
        "shot_statistics.csv": shots,
        "player_summary.csv": summary
    }

    for filename, dataframe in datasets.items():
        path = output_dir / filename
        dataframe.to_csv(path, index=False)

        print(f"Saved {len(dataframe)} records to {path}")

    quality_path = output_dir / "data_quality.json"

    with quality_path.open("w") as f:
        json.dump(quality, f, indent=2, allow_nan=False)

    print(f"Saved data quality metrics to {quality_path}")

    return output_dir
