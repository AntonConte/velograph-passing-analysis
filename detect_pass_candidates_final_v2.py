import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd



# Existing project observations currently treat field_4 as REAR
# and field_2 as FRONT. If Jamie confirms they are swapped,
# change only these two names.
FRONT_FIELD = "field_2"
REAR_FIELD = "field_4"

# Ignore tiny near-zero noise and top-end saturation/no-return values.
# This is a sensor-quality range, NOT a close-pass cutoff.
MIN_VALID_DISTANCE = 50
MAX_VALID_DISTANCE = 1200

# Tolerate short zero/noisy dropouts without splitting one pass.
MAX_DROPOUT_SAMPLES = 3

# During the overlap, both sensors should be seeing roughly the
# same object at roughly the same distance.
MAX_SENSOR_DIFFERENCE = 100
MAX_SENSOR_RELATIVE_DIFFERENCE = 0.25

MIN_REAR_DETECTIONS = 4
MIN_FRONT_DETECTIONS = 4
MIN_OVERLAP_DETECTIONS = 3
MIN_SIMILAR_OVERLAP_DETECTIONS = 3
MIN_SIMILAR_OVERLAP_RATIO = 0.65

# Reject clearly unrealistic event durations.
MIN_EVENT_DURATION_SECONDS = 0.08
MAX_EVENT_DURATION_SECONDS = 3.0

DECODED_FOLDER = Path("synthetic_data")
OUTPUT_FOLDER = Path("Data/Pass Candidates Final V2")
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

OUTPUT_COLUMNS = [
    "source_file",
    "event_id",
    "start_sample",
    "end_sample",
    "event_duration_seconds",
    "estimated_gps_seconds",
    "gps_time",
    "lat",
    "lon",
    "velocity",
    "heading",
    "candidate_distance",
    "candidate_min_distance",
    "raw_min_distance",
    "median_front_distance",
    "median_rear_distance",
    "median_sensor_difference",
    "gps_time_difference_seconds",
    "rear_detections",
    "front_detections",
    "overlap_count",
    "similar_overlap_count",
    "similar_overlap_ratio",
    "timing_slope",
    "timing_rmse_seconds",
]


def time_to_seconds(value):
    parsed = datetime.strptime(value, "%H:%M:%S")
    return parsed.hour * 3600 + parsed.minute * 60 + parsed.second


def valid_gps(lat, lon):
    if not np.isfinite(lat) or not np.isfinite(lon):
        return False
    if abs(lat) > 90 or abs(lon) > 180:
        return False
    if abs(lat) < 1e-9 and abs(lon) < 1e-9:
        return False
    return True


def fill_short_false_gaps(series, max_gap):
    """Fill short False runs surrounded by True values."""
    values = series.astype(bool).to_numpy().copy()
    i = 0

    while i < len(values):
        if values[i]:
            i += 1
            continue

        gap_start = i

        while i < len(values) and not values[i]:
            i += 1

        gap_end = i - 1
        gap_length = gap_end - gap_start + 1

        has_true_before = gap_start > 0 and values[gap_start - 1]
        has_true_after = i < len(values) and values[i]

        if (
            gap_length <= max_gap
            and has_true_before
            and has_true_after
        ):
            values[gap_start:gap_end + 1] = True

    return pd.Series(values, index=series.index)


def process_file(source_file):
    with source_file.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    lidar_records = []
    gps_records = []

    lidar_elapsed_seconds = 0.0
    lidar_index = 0

    for row in rows:
        if not row:
            continue

        packet_type = row[0]

        if packet_type == "3" and len(row) >= 6:
            try:
                period_us = int(row[1])
                lidar_elapsed_seconds += period_us / 1_000_000

                lidar_records.append(
                    {
                        "sample": lidar_index,
                        "period_us": period_us,
                        "lidar_elapsed_seconds": lidar_elapsed_seconds,
                        "field_2": int(row[2]),
                        "field_3": int(row[3]),
                        "field_4": int(row[4]),
                        "field_5": int(row[5]),
                    }
                )
                lidar_index += 1
            except (ValueError, IndexError):
                continue

        elif packet_type == "1" and len(row) >= 8:
            try:
                latitude = -abs(float(row[3]))
                longitude = float(row[4])

                if not valid_gps(latitude, longitude):
                    continue

                gps_records.append(
                    {
                        "time": row[2],
                        "lat": latitude,
                        "lon": longitude,
                        "velocity": float(row[6]),
                        "heading": float(row[7]),
                        "lidar_elapsed_seconds": lidar_elapsed_seconds,
                    }
                )
            except (ValueError, IndexError):
                continue

    if len(lidar_records) == 0 or len(gps_records) < 2:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    lidar_df = pd.DataFrame(lidar_records)
    gps_df = pd.DataFrame(gps_records)

    # Convert GPS HH:MM:SS into continuous seconds.
    raw_gps_seconds = [time_to_seconds(v) for v in gps_df["time"]]
    continuous_gps_seconds = []

    day_offset = 0
    previous = None

    for value in raw_gps_seconds:
        adjusted = value + day_offset

        if previous is not None and adjusted < previous:
            day_offset += 24 * 3600
            adjusted = value + day_offset

        continuous_gps_seconds.append(adjusted)
        previous = adjusted

    gps_df["gps_seconds"] = continuous_gps_seconds

    # Calibrate LiDAR elapsed time to GPS clock.
    x = gps_df["lidar_elapsed_seconds"].to_numpy(dtype=float)
    y = gps_df["gps_seconds"].to_numpy(dtype=float)

    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    rmse = float(np.sqrt(np.mean((y - predicted) ** 2)))

    # No strict 500 cutoff here. A reading is considered plausible
    # when it is >0 and within the observed sensor range.
    front_raw_active = (
        (lidar_df[FRONT_FIELD] >= MIN_VALID_DISTANCE)
        & (lidar_df[FRONT_FIELD] <= MAX_VALID_DISTANCE)
    )

    rear_raw_active = (
        (lidar_df[REAR_FIELD] >= MIN_VALID_DISTANCE)
        & (lidar_df[REAR_FIELD] <= MAX_VALID_DISTANCE)
    )

    # Tolerate short zero/noisy dropouts on each sensor.
    lidar_df["front_active"] = fill_short_false_gaps(
        front_raw_active,
        MAX_DROPOUT_SAMPLES,
    )

    lidar_df["rear_active"] = fill_short_false_gaps(
        rear_raw_active,
        MAX_DROPOUT_SAMPLES,
    )

    lidar_df["either_active"] = (
        lidar_df["front_active"]
        | lidar_df["rear_active"]
    )

    # Also tolerate brief total dropouts during one pass.
    lidar_df["either_active"] = fill_short_false_gaps(
        lidar_df["either_active"],
        MAX_DROPOUT_SAMPLES,
    )

    lidar_df["new_event"] = (
        lidar_df["either_active"]
        & ~lidar_df["either_active"].shift(fill_value=False)
    )

    lidar_df["event_id"] = lidar_df["new_event"].cumsum()

    active = lidar_df[lidar_df["either_active"]].copy()
    candidates = []

    final_sample = int(lidar_df["sample"].iloc[-1])

    for event_id, event in active.groupby("event_id"):
        if event.empty:
            continue

        start_sample = int(event["sample"].iloc[0])
        end_sample = int(event["sample"].iloc[-1])

        # Boundary events may be incomplete.
        if start_sample == 0 or end_sample == final_sample:
            continue

        start_elapsed = float(event["lidar_elapsed_seconds"].iloc[0])
        end_elapsed = float(event["lidar_elapsed_seconds"].iloc[-1])
        event_duration = end_elapsed - start_elapsed

        if event_duration < MIN_EVENT_DURATION_SECONDS:
            continue

        if event_duration > MAX_EVENT_DURATION_SECONDS:
            continue

        rear_rows = event[event["rear_active"]]
        front_rows = event[event["front_active"]]

        rear_count = len(rear_rows)
        front_count = len(front_rows)

        if rear_count < MIN_REAR_DETECTIONS:
            continue

        if front_count < MIN_FRONT_DETECTIONS:
            continue

        first_rear = rear_rows.index.min()
        last_rear = rear_rows.index.max()
        first_front = front_rows.index.min()
        last_front = front_rows.index.max()

        # Required pass direction:
        # rear first -> front joins -> rear disappears -> front last.
        if not (
            first_rear < first_front
            and last_rear < last_front
        ):
            continue

        overlap = event[
            event["rear_active"]
            & event["front_active"]
        ].copy()

        overlap_count = len(overlap)

        if overlap_count < MIN_OVERLAP_DETECTIONS:
            continue

        # Gap-filled samples help continuity, but only real >0
        # readings are used to estimate distance.
        measured_overlap = overlap[
            (overlap[REAR_FIELD] >= MIN_VALID_DISTANCE)
            & (overlap[FRONT_FIELD] >= MIN_VALID_DISTANCE)
            & (overlap[REAR_FIELD] <= MAX_VALID_DISTANCE)
            & (overlap[FRONT_FIELD] <= MAX_VALID_DISTANCE)
        ].copy()

        if len(measured_overlap) < MIN_OVERLAP_DETECTIONS:
            continue

        measured_overlap["sensor_difference"] = (
            measured_overlap[REAR_FIELD]
            - measured_overlap[FRONT_FIELD]
        ).abs()

        measured_overlap["sensor_mean"] = (
            measured_overlap[REAR_FIELD]
            + measured_overlap[FRONT_FIELD]
        ) / 2.0

        measured_overlap["relative_difference"] = (
            measured_overlap["sensor_difference"]
            / measured_overlap["sensor_mean"]
        )

        similar_overlap = measured_overlap[
            (
                measured_overlap["sensor_difference"]
                <= MAX_SENSOR_DIFFERENCE
            )
            & (
                measured_overlap["relative_difference"]
                <= MAX_SENSOR_RELATIVE_DIFFERENCE
            )
        ].copy()

        similar_overlap_count = len(similar_overlap)
        similar_overlap_ratio = (
            similar_overlap_count / len(measured_overlap)
        )

        if similar_overlap_count < MIN_SIMILAR_OVERLAP_DETECTIONS:
            continue

        if similar_overlap_ratio < MIN_SIMILAR_OVERLAP_RATIO:
            continue

        # Robust passing-distance estimate:
        # average front/rear for each stable overlap sample,
        # then take the median across the sustained overlap.
        pair_distances = (
            similar_overlap[REAR_FIELD].to_numpy(dtype=float)
            + similar_overlap[FRONT_FIELD].to_numpy(dtype=float)
        ) / 2.0

        candidate_distance = float(np.median(pair_distances))

        valid_rear_values = event.loc[
            (
                event[REAR_FIELD] >= MIN_VALID_DISTANCE
            )
            & (
                event[REAR_FIELD] <= MAX_VALID_DISTANCE
            ),
            REAR_FIELD,
        ]

        valid_front_values = event.loc[
            (
                event[FRONT_FIELD] >= MIN_VALID_DISTANCE
            )
            & (
                event[FRONT_FIELD] <= MAX_VALID_DISTANCE
            ),
            FRONT_FIELD,
        ]

        if valid_rear_values.empty or valid_front_values.empty:
            continue

        raw_min_distance = int(
            min(
                valid_rear_values.min(),
                valid_front_values.min(),
            )
        )

        median_front_distance = float(
            np.median(similar_overlap[FRONT_FIELD])
        )

        median_rear_distance = float(
            np.median(similar_overlap[REAR_FIELD])
        )

        median_sensor_difference = float(
            np.median(similar_overlap["sensor_difference"])
        )

        # Link event midpoint to nearest GPS fix.
        midpoint_elapsed = (start_elapsed + end_elapsed) / 2
        estimated_gps_seconds = slope * midpoint_elapsed + intercept

        nearest_index = (
            (gps_df["gps_seconds"] - estimated_gps_seconds)
            .abs()
            .idxmin()
        )

        nearest_gps = gps_df.loc[nearest_index]

        candidates.append(
            {
                "source_file": source_file.name,
                "event_id": int(event_id),
                "start_sample": start_sample,
                "end_sample": end_sample,
                "event_duration_seconds": event_duration,
                "estimated_gps_seconds": estimated_gps_seconds,
                "gps_time": nearest_gps["time"],
                "lat": nearest_gps["lat"],
                "lon": nearest_gps["lon"],
                "velocity": nearest_gps["velocity"],
                "heading": nearest_gps["heading"],
                "candidate_distance": candidate_distance,
                # Kept for compatibility with downstream scripts.
                "candidate_min_distance": candidate_distance,
                "raw_min_distance": raw_min_distance,
                "median_front_distance": median_front_distance,
                "median_rear_distance": median_rear_distance,
                "median_sensor_difference": median_sensor_difference,
                "gps_time_difference_seconds": abs(
                    nearest_gps["gps_seconds"]
                    - estimated_gps_seconds
                ),
                "rear_detections": rear_count,
                "front_detections": front_count,
                "overlap_count": overlap_count,
                "similar_overlap_count": similar_overlap_count,
                "similar_overlap_ratio": similar_overlap_ratio,
                "timing_slope": slope,
                "timing_rmse_seconds": rmse,
            }
        )

    return pd.DataFrame(
        candidates,
        columns=OUTPUT_COLUMNS,
    )


def main():
    decoded_files = sorted(
        DECODED_FOLDER.glob("*.csv")
    )

    if not decoded_files:
        print("No decoded CSV files found:")
        print(DECODED_FOLDER)
        return

    print("Decoded files:", len(decoded_files))
    print()
    print("FINAL DETECTOR SETTINGS")
    print("Rear sensor:", REAR_FIELD)
    print("Front sensor:", FRONT_FIELD)
    print("Valid distance range:", MIN_VALID_DISTANCE, "to", MAX_VALID_DISTANCE)
    print("Max brief dropout:", MAX_DROPOUT_SAMPLES, "samples")
    print("Max sensor difference:", MAX_SENSOR_DIFFERENCE)
    print("Max relative sensor difference:", MAX_SENSOR_RELATIVE_DIFFERENCE)
    print("Min similar-overlap ratio:", MIN_SIMILAR_OVERLAP_RATIO)
    print("Max event duration:", MAX_EVENT_DURATION_SECONDS, "seconds")
    print()

    total_candidates = 0
    files_with_candidates = 0

    for index, source_file in enumerate(decoded_files, start=1):
        output_file = (
            OUTPUT_FOLDER
            / (source_file.stem + "_pass_candidates.csv")
        )

        print(
            f"[{index}/{len(decoded_files)}] "
            f"{source_file.name}"
        )

        try:
            result = process_file(source_file)
        except Exception as error:
            print("  FAILED:", error)
            continue

        result.to_csv(output_file, index=False)

        count = len(result)
        total_candidates += count

        if count > 0:
            files_with_candidates += 1

        print("  Final candidates:", count)

    print()
    print("=" * 70)
    print("DONE")
    print("Files with final candidates:", files_with_candidates)
    print("Total final candidates:", total_candidates)
    print("Saved in:")
    print(OUTPUT_FOLDER)


if __name__ == "__main__":
    main()
