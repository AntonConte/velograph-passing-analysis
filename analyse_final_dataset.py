from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT_FILE = Path(
    "Data/all_pass_candidates_final_v2_with_road_features.csv"
)

OUTPUT_FOLDER = Path(
    "Data/Final Analysis"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

CLEAN_FILE = (
    OUTPUT_FOLDER
    / "final_candidate_passes_cleaned.csv"
)

SUMMARY_FILE = (
    OUTPUT_FOLDER
    / "final_analysis_summary.txt"
)

# Broad Adelaide metropolitan sanity bounds.
# These are only used to remove obvious out-of-area recordings
# such as the Canberra cluster around longitude 149.
MIN_LAT = -35.6
MAX_LAT = -34.4
MIN_LON = 138.3
MAX_LON = 139.2

# GPS-to-road snaps much larger than this are treated as unreliable.
MAX_ROAD_MATCH_DISTANCE_M = 30.0


def save_histogram(df):
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.hist(
        df["candidate_distance"].dropna(),
        bins=40
    )

    ax.set_title(
        "Candidate Passing Distance Distribution"
    )

    ax.set_xlabel(
        "Candidate passing distance (native LiDAR units)"
    )

    ax.set_ylabel(
        "Candidate events"
    )

    fig.tight_layout()

    output_file = (
        OUTPUT_FOLDER
        / "01_passing_distance_histogram.png"
    )

    fig.savefig(
        output_file,
        dpi=180
    )

    plt.close(
        fig
    )


def save_highway_counts(df):
    counts = (
        df["highway"]
        .fillna("Unknown")
        .value_counts()
        .head(12)
        .sort_values()
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(
        counts.index,
        counts.values
    )

    ax.set_title(
        "Candidate Passing Events by OSM Road Type"
    )

    ax.set_xlabel(
        "Candidate events"
    )

    ax.set_ylabel(
        "OSM highway type"
    )

    fig.tight_layout()

    output_file = (
        OUTPUT_FOLDER
        / "02_candidate_counts_by_road_type.png"
    )

    fig.savefig(
        output_file,
        dpi=180
    )

    plt.close(
        fig
    )


def save_distance_by_highway(df):
    top_types = (
        df["highway"]
        .dropna()
        .value_counts()
        .head(8)
        .index
        .tolist()
    )

    groups = []

    labels = []

    for road_type in top_types:
        values = (
            df.loc[
                df["highway"] == road_type,
                "candidate_distance",
            ]
            .dropna()
            .to_numpy()
        )

        if len(values) == 0:
            continue

        groups.append(
            values
        )

        labels.append(
            road_type
        )

    if not groups:
        return

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.boxplot(
        groups,
        tick_labels=labels,
        showfliers=False
    )

    ax.set_title(
        "Candidate Passing Distance by Road Type"
    )

    ax.set_xlabel(
        "OSM highway type"
    )

    ax.set_ylabel(
        "Candidate passing distance (native LiDAR units)"
    )

    ax.tick_params(
        axis="x",
        rotation=35
    )

    fig.tight_layout()

    output_file = (
        OUTPUT_FOLDER
        / "03_passing_distance_by_road_type.png"
    )

    fig.savefig(
        output_file,
        dpi=180
    )

    plt.close(
        fig
    )


def cycleway_present(row):
    columns = [
        "cycleway",
        "cycleway_left",
        "cycleway_right",
        "cycleway_both",
    ]

    for column in columns:
        if column not in row.index:
            continue

        value = row[column]

        if pd.isna(value):
            continue

        text = str(
            value
        ).strip().lower()

        if (
            text
            and text
            not in {
                "no",
                "none",
                "nan",
            }
        ):
            return True

    return False


def save_cycleway_comparison(df):
    work = df.copy()

    work[
        "has_cycleway_tag"
    ] = work.apply(
        cycleway_present,
        axis=1
    )

    groups = []

    labels = []

    for value, label in [
        (False, "No cycleway tag"),
        (True, "Cycleway tag"),
    ]:
        values = (
            work.loc[
                work[
                    "has_cycleway_tag"
                ] == value,
                "candidate_distance",
            ]
            .dropna()
            .to_numpy()
        )

        if len(values) == 0:
            continue

        groups.append(
            values
        )

        labels.append(
            label
        )

    if len(groups) < 2:
        return

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.boxplot(
        groups,
        tick_labels=labels,
        showfliers=False
    )

    ax.set_title(
        "Candidate Passing Distance by Cycleway Tag"
    )

    ax.set_ylabel(
        "Candidate passing distance (native LiDAR units)"
    )

    fig.tight_layout()

    output_file = (
        OUTPUT_FOLDER
        / "04_passing_distance_cycleway_comparison.png"
    )

    fig.savefig(
        output_file,
        dpi=180
    )

    plt.close(
        fig
    )


def save_map(df):
    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    ax.scatter(
        df["lon"],
        df["lat"],
        s=4,
        alpha=0.4
    )

    ax.set_title(
        "Road-linked Candidate Passing Events"
    )

    ax.set_xlabel(
        "Longitude"
    )

    ax.set_ylabel(
        "Latitude"
    )

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    fig.tight_layout()

    output_file = (
        OUTPUT_FOLDER
        / "05_candidate_pass_map.png"
    )

    fig.savefig(
        output_file,
        dpi=180
    )

    plt.close(
        fig
    )


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing input file: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    original_count = len(
        df
    )

    required = [
        "lat",
        "lon",
        "candidate_distance",
        "distance_to_osm_edge_m",
    ]

    for column in required:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    valid_gps = (
        df["lat"].between(
            MIN_LAT,
            MAX_LAT
        )
        & df["lon"].between(
            MIN_LON,
            MAX_LON
        )
    )

    outside_area_count = int(
        (
            ~valid_gps
        ).sum()
    )

    valid_road_match = (
        df[
            "distance_to_osm_edge_m"
        ]
        <= MAX_ROAD_MATCH_DISTANCE_M
    )

    poor_road_match_count = int(
        (
            valid_gps
            & ~valid_road_match
        ).sum()
    )

    clean = (
        df[
            valid_gps
            & valid_road_match
        ]
        .copy()
    )

    clean = clean.dropna(
        subset=[
            "candidate_distance",
            "lat",
            "lon",
        ]
    )

    clean.to_csv(
        CLEAN_FILE,
        index=False
    )

    save_histogram(
        clean
    )

    save_highway_counts(
        clean
    )

    save_distance_by_highway(
        clean
    )

    save_cycleway_comparison(
        clean
    )

    save_map(
        clean
    )

    highway_counts = (
        clean[
            "highway"
        ]
        .fillna(
            "Unknown"
        )
        .value_counts()
    )

    summary_lines = [
        "FINAL CANDIDATE PASS ANALYSIS",
        "=" * 50,
        "",
        f"Original road-linked candidates: {original_count}",
        f"Removed outside Adelaide sanity bounds: {outside_area_count}",
        f"Removed road matches > {MAX_ROAD_MATCH_DISTANCE_M:.0f} m: {poor_road_match_count}",
        f"Final cleaned candidate events: {len(clean)}",
        "",
        "Candidate distance summary (native LiDAR units):",
        clean[
            "candidate_distance"
        ].describe().to_string(),
        "",
        "GPS-to-road match distance summary (metres):",
        clean[
            "distance_to_osm_edge_m"
        ].describe().to_string(),
        "",
        "Candidate events by highway type:",
        highway_counts.to_string(),
        "",
        "IMPORTANT INTERPRETATION NOTE:",
        (
            "These are candidate passing events, not independently "
            "verified vehicle passes."
        ),
        (
            "Raw event counts by road type do not measure risk because "
            "cycling exposure/distance travelled on each road type is "
            "not included in this dataset."
        ),
    ]

    SUMMARY_FILE.write_text(
        "\n".join(
            summary_lines
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 70)
    print("FINAL ANALYSIS QC COMPLETE")
    print(
        "Original road-linked candidates:",
        original_count
    )
    print(
        "Removed outside area:",
        outside_area_count
    )
    print(
        "Removed road matches > "
        f"{MAX_ROAD_MATCH_DISTANCE_M:.0f} m:",
        poor_road_match_count
    )
    print(
        "Final cleaned candidates:",
        len(clean)
    )
    print()
    print(
        "Clean CSV:"
    )
    print(
        CLEAN_FILE
    )
    print()
    print(
        "Graphs and summary:"
    )
    print(
        OUTPUT_FOLDER
    )


if __name__ == "__main__":
    main()
