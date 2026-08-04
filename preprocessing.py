"""Prepare aligned Guangzhou arrival trajectories for the TCVAE pipeline.

This script consumes the already cleaned Guangzhou arrivals produced by
``guangzhou_preprocess.ipynb``.  It deliberately mirrors the preprocessing
sequence used by the deep-traffic-generation-paper project:

    query -> assign_id -> resample(200) -> unwrap -> eval -> compute_xy

After resampling, each arrival is translated in projected coordinates so that
its final sample ends at the same reference point (ZGGG by default).  A
translation preserves the shape, track, groundspeed, altitude and timing of a
trajectory while making the endpoint alignment explicit.

The output is a Parquet file compatible with the ``Data Preparation`` cell in
``Guangzhou_tcvae.ipynb``.  It is intentionally written under ``data/raw``
with a new filename, so the existing training NPZ is never overwritten.

Run with the environment that contains traffic, for example:

    E:\\Users\\93176\\anaconda3\\envs\\traffic\\python.exe preprocessing.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from cartes.crs import EuroPP
from pyproj import Transformer
from traffic.core import Traffic


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = (
    PROJECT_DIR.parent
    / "deep-traffic-generation-paper"
    / "data"
    / "landing_guangzhou.parquet"
)
DEFAULT_OUTPUT = (
    PROJECT_DIR / "data" / "raw" / "landing_guangzhou_traffic_aligned.parquet"
)

# Guangzhou Baiyun Airport.  This is the common endpoint assigned to every
# arrival after the traffic-library resampling/projection stage.
ZGGG_LATITUDE = 23.389627
ZGGG_LONGITUDE = 113.307648

REQUIRED_COLUMNS = {
    "flight_id",
    "timestamp",
    "latitude",
    "longitude",
    "altitude",
    "groundspeed",
    "track",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resample and endpoint-align cleaned Guangzhou arrivals."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Cleaned arrival Parquet from guangzhou_preprocess.ipynb.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="New Parquet consumed when rebuilding the TCVAE input NPZ.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=200,
        help="Number of samples per trajectory after traffic resampling.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=7,
        help="Workers passed to traffic LazyTraffic.eval().",
    )
    parser.add_argument(
        "--endpoint-latitude",
        type=float,
        default=ZGGG_LATITUDE,
        help="Latitude of the common final point.",
    )
    parser.add_argument(
        "--endpoint-longitude",
        type=float,
        default=ZGGG_LONGITUDE,
        help="Longitude of the common final point.",
    )
    parser.add_argument(
        "--max-flights",
        type=int,
        default=None,
        help="Optional deterministic subset for a quick smoke test.",
    )
    return parser.parse_args()


def read_cleaned_arrivals(path: Path, max_flights: int | None) -> pd.DataFrame:
    """Load and validate the cleaned, TCVAE-compatible arrival table."""
    if not path.exists():
        raise FileNotFoundError(f"Source data not found: {path}")

    data = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Source data is missing required columns: {sorted(missing)}")

    data = data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values(["flight_id", "timestamp"])

    # ``Traffic.assign_id()`` derives IDs from callsign/icao24.  The cleaned
    # Guangzhou table has only ``icao`` and would otherwise be relabelled as
    # ``None_000``, losing the source identity.  Keep an auditable copy and
    # supply the fields required by assign_id while still using that step.
    data["source_flight_id"] = data["flight_id"].astype(str)
    data["callsign"] = data["source_flight_id"]
    data["icao24"] = data["icao"].astype(str) if "icao" in data else "unknown"

    if max_flights is not None:
        ids = data["flight_id"].drop_duplicates().iloc[:max_flights]
        data = data[data["flight_id"].isin(ids)].copy()

    return data


def traffic_preprocess(data: pd.DataFrame, samples: int, jobs: int) -> Traffic:
    """Apply the same traffic-library sequence as the paper reproduction."""
    # ``query`` removes invalid numeric navigation samples before resampling.
    # ``assign_id`` makes the trajectory identifier explicit to traffic.
    lazy = (
        Traffic(data)
        .query(
            "track == track and groundspeed == groundspeed and "
            "altitude == altitude and latitude == latitude and longitude == longitude"
        )
        .assign_id()
        .resample(samples)
        .unwrap()
    )
    processed = lazy.eval(max_workers=jobs, desc="traffic preprocessing")
    return processed.compute_xy(projection=EuroPP())


def _translate_endpoint(
    group: pd.DataFrame,
    target_x: float,
    target_y: float,
) -> pd.DataFrame:
    """Translate one resampled trajectory without changing temporal order."""
    group = group.sort_values("timestamp").copy()
    group["x"] += target_x - float(group["x"].iloc[-1])
    group["y"] += target_y - float(group["y"].iloc[-1])
    return group


def align_endpoints(
    traffic: Traffic,
    endpoint_latitude: float,
    endpoint_longitude: float,
) -> pd.DataFrame:
    """Align all trajectory endpoints and convert the shifted points to WGS84."""
    projection = EuroPP()
    to_xy = Transformer.from_crs("EPSG:4326", projection, always_xy=True)
    to_wgs84 = Transformer.from_crs(projection, "EPSG:4326", always_xy=True)
    target_x, target_y = to_xy.transform(endpoint_longitude, endpoint_latitude)

    aligned = pd.concat(
        [
            _translate_endpoint(group, target_x, target_y)
            for _, group in traffic.data.groupby("flight_id", sort=False)
        ],
        ignore_index=True,
    )
    longitude, latitude = to_wgs84.transform(
        aligned["x"].to_numpy(), aligned["y"].to_numpy()
    )
    aligned["longitude"] = longitude
    aligned["latitude"] = latitude
    return aligned


def finalise_for_tcvae(data: pd.DataFrame) -> pd.DataFrame:
    """Restore the fields expected by the TCVAE input-building cell."""
    data = data.sort_values(["flight_id", "timestamp"]).copy()
    if "source_flight_id" not in data:
        raise ValueError("The original flight identifier was not retained")
    # Keep the original Guangzhou ID in the result.  traffic's generated ID is
    # useful during lazy evaluation but is not the dataset's stable identifier.
    data["flight_id"] = data["source_flight_id"]
    data = data.sort_values(["flight_id", "timestamp"]).copy()
    data["timedelta"] = data.groupby("flight_id")["timestamp"].transform(
        lambda timestamps: (timestamps - timestamps.iloc[0]).dt.total_seconds()
    )

    # ``unwrap`` produces a continuous heading.  Keep it for auditability, and
    # expose the wrapped form expected by the existing TCVAE Notebook.
    if "track_unwrapped" not in data:
        raise ValueError("traffic.unwrap() did not produce track_unwrapped")
    data["track"] = np.mod(data["track_unwrapped"], 360.0)

    columns: Iterable[str] = [
        "flight_id",
        "source_flight_id",
        "timestamp",
        "latitude",
        "longitude",
        "altitude",
        "groundspeed",
        "track",
        "track_unwrapped",
        "timedelta",
        "x",
        "y",
    ]
    available = [column for column in columns if column in data.columns]
    return data[available].reset_index(drop=True)


def main() -> None:
    args = parse_args()
    if args.samples != 200:
        raise ValueError("The current TCVAE architecture expects exactly 200 samples.")
    if args.max_flights is not None and args.max_flights <= 0:
        raise ValueError("--max-flights must be positive")

    raw = read_cleaned_arrivals(args.source, args.max_flights)
    print(
        f"Loaded {raw['flight_id'].nunique():,} arrivals and {len(raw):,} points from {args.source}"
    )
    processed = traffic_preprocess(raw, args.samples, args.jobs)
    aligned = align_endpoints(
        processed, args.endpoint_latitude, args.endpoint_longitude
    )
    output = finalise_for_tcvae(aligned)

    endpoint_error = output.groupby("flight_id", sort=False).tail(1)
    max_endpoint_error = np.hypot(
        endpoint_error["x"] - endpoint_error["x"].iloc[0],
        endpoint_error["y"] - endpoint_error["y"].iloc[0],
    ).max()
    lengths = output.groupby("flight_id", sort=False).size()
    if not (lengths == args.samples).all():
        raise RuntimeError("traffic resampling did not produce equal-length trajectories")
    if max_endpoint_error > 1e-5:
        raise RuntimeError("Endpoint alignment validation failed")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.output, index=False)
    print(f"Saved {len(lengths):,} aligned arrivals to {args.output}")
    print(f"Samples per arrival: {args.samples}; endpoint spread: {max_endpoint_error:.3g} m")


if __name__ == "__main__":
    main()
