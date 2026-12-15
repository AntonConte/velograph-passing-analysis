import math
import time
from pathlib import Path

import numpy as np
import osmnx as ox
import pandas as pd
from pyproj import Transformer


# ============================================================
# FINAL V2 PASS -> ROAD FEATURE PIPELINE
#
# Uses the locked V2 candidate detector outputs and deliberately skips
# full Leuven map matching for the final bulk road-feature assignment.
# It uses each already GPS-linked candidate pass and snaps that
# point directly to the nearest OSM bikeable edge.
#
# This is much faster and is suitable for attaching road
# attributes to candidate passing events.
# ============================================================

PASS_FOLDER = Path(
    "Data/Pass Candidates Final V2"
)

OUTPUT_FOLDER = Path(
    "Data/Pass Candidates Final V2 With Road Features"
)

OSM_CACHE_FOLDER = Path(
    "Data/OSM Tile Cache"
)

COMBINED_FILE = Path(
    "Data/all_pass_candidates_final_v2_with_road_features.csv"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

OSM_CACHE_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# Roughly 5 km latitude/longitude tiles around Adelaide.
# Each tile gets a small overlap buffer so points close to a
# tile boundary can still snap to nearby roads.
TILE_SIZE_DEGREES = 0.05
BBOX_BUFFER_DEGREES = 0.01

MAX_OSM_RETRIES = 4


FEATURE_COLUMNS = [
    "road_match_method",
    "segment_from_node",
    "segment_to_node",
    "segment_key",
    "distance_to_osm_edge_m",
    "road_name",
    "highway",
    "maxspeed",
    "lanes",
    "cycleway",
    "cycleway_left",
    "cycleway_right",
    "cycleway_both",
    "surface",
    "bicycle",
    "access",
    "service",
    "oneway",
    "edge_length_m",
]


def clean_attribute(value):
    if value is None:
        return None

    if isinstance(
        value,
        (list, tuple, set)
    ):
        return "; ".join(
            str(item)
            for item in value
        )

    return value


def tile_key(
    lat,
    lon
):
    lat_index = math.floor(
        lat
        / TILE_SIZE_DEGREES
    )

    lon_index = math.floor(
        lon
        / TILE_SIZE_DEGREES
    )

    return (
        lat_index,
        lon_index
    )


def graph_cache_path(
    key
):
    lat_index, lon_index = key

    return (
        OSM_CACHE_FOLDER
        / (
            f"tile_{lat_index}_{lon_index}.graphml"
        )
    )


def download_or_load_graph(
    key,
    points
):
    cache_file = (
        graph_cache_path(
            key
        )
    )

    if cache_file.exists():
        print(
            "  Loading cached OSM tile:",
            cache_file.name
        )

        return ox.load_graphml(
            cache_file
        )

    left = (
        float(
            points["lon"].min()
        )
        - BBOX_BUFFER_DEGREES
    )

    right = (
        float(
            points["lon"].max()
        )
        + BBOX_BUFFER_DEGREES
    )

    bottom = (
        float(
            points["lat"].min()
        )
        - BBOX_BUFFER_DEGREES
    )

    top = (
        float(
            points["lat"].max()
        )
        + BBOX_BUFFER_DEGREES
    )

    last_error = None

    for attempt in range(
        1,
        MAX_OSM_RETRIES + 1
    ):
        try:
            print(
                "  Downloading OSM tile",
                key,
                f"(attempt {attempt}/{MAX_OSM_RETRIES})"
            )

            graph = ox.graph_from_bbox(
                (
                    left,
                    bottom,
                    right,
                    top
                ),
                network_type="bike",
                simplify=False
            )

            ox.save_graphml(
                graph,
                cache_file
            )

            print(
                "  Cached:",
                cache_file
            )

            return graph

        except Exception as error:
            last_error = error

            print(
                "  OSM request failed:",
                error
            )

            if attempt < MAX_OSM_RETRIES:
                wait_seconds = (
                    5
                    * (2 ** (attempt - 1))
                )

                print(
                    "  Retrying after",
                    wait_seconds,
                    "seconds..."
                )

                time.sleep(
                    wait_seconds
                )

    raise RuntimeError(
        f"Could not download OSM tile {key}: {last_error}"
    )


def edge_attributes(
    graph,
    u,
    v,
    k
):
    data = graph.get_edge_data(
        u,
        v,
        k
    )

    if data is None:
        data = graph.get_edge_data(
            v,
            u,
            k
        )

    if data is None:
        return {
            name: None
            for name in FEATURE_COLUMNS
            if name not in {
                "road_match_method",
                "segment_from_node",
                "segment_to_node",
                "segment_key",
                "distance_to_osm_edge_m",
            }
        }

    return {
        "road_name":
            clean_attribute(
                data.get(
                    "name"
                )
            ),

        "highway":
            clean_attribute(
                data.get(
                    "highway"
                )
            ),

        "maxspeed":
            clean_attribute(
                data.get(
                    "maxspeed"
                )
            ),

        "lanes":
            clean_attribute(
                data.get(
                    "lanes"
                )
            ),

        "cycleway":
            clean_attribute(
                data.get(
                    "cycleway"
                )
            ),

        "cycleway_left":
            clean_attribute(
                data.get(
                    "cycleway:left"
                )
            ),

        "cycleway_right":
            clean_attribute(
                data.get(
                    "cycleway:right"
                )
            ),

        "cycleway_both":
            clean_attribute(
                data.get(
                    "cycleway:both"
                )
            ),

        "surface":
            clean_attribute(
                data.get(
                    "surface"
                )
            ),

        "bicycle":
            clean_attribute(
                data.get(
                    "bicycle"
                )
            ),

        "access":
            clean_attribute(
                data.get(
                    "access"
                )
            ),

        "service":
            clean_attribute(
                data.get(
                    "service"
                )
            ),

        "oneway":
            clean_attribute(
                data.get(
                    "oneway"
                )
            ),

        "edge_length_m":
            clean_attribute(
                data.get(
                    "length"
                )
            ),
    }


def load_all_candidates():
    files = sorted(
        PASS_FOLDER.glob(
            "*_pass_candidates.csv"
        )
    )

    frames = []

    for candidate_file in files:
        try:
            frame = pd.read_csv(
                candidate_file
            )

        except pd.errors.EmptyDataError:
            continue

        if frame.empty:
            continue

        if not {
            "lat",
            "lon",
        }.issubset(
            frame.columns
        ):
            continue

        frame = frame.copy()

        if "source_file" not in frame.columns:
            frame[
                "source_file"
            ] = candidate_file.name.replace(
                "_pass_candidates.csv",
                ".csv"
            )

        frame[
            "_candidate_output_name"
        ] = candidate_file.name.replace(
            "_pass_candidates.csv",
            "_pass_candidates_features.csv"
        )

        frames.append(
            frame
        )

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    combined[
        "lat"
    ] = pd.to_numeric(
        combined["lat"],
        errors="coerce"
    )

    combined[
        "lon"
    ] = pd.to_numeric(
        combined["lon"],
        errors="coerce"
    )

    combined = combined.dropna(
        subset=[
            "lat",
            "lon",
        ]
    ).copy()

    # This project is Adelaide/South Australia data.
    # Reject obviously broken latitude sign outputs rather than
    # snapping them to roads on the other side of the planet.
    invalid = (
        (combined["lat"] > 0)
        | (combined["lat"].abs() > 90)
        | (combined["lon"].abs() > 180)
    )

    if invalid.any():
        print(
            "WARNING:",
            int(
                invalid.sum()
            ),
            "candidate rows have invalid/positive latitude "
            "and will be excluded from this fast run."
        )

        combined = combined[
            ~invalid
        ].copy()

    return combined


def main():
    candidates = (
        load_all_candidates()
    )

    if candidates.empty:
        print(
            "No usable GPS-linked candidate passes found."
        )
        return

    print(
        "Candidate passes loaded:",
        len(candidates)
    )

    candidates[
        "_tile"
    ] = [
        tile_key(
            lat,
            lon
        )
        for lat, lon in zip(
            candidates["lat"],
            candidates["lon"]
        )
    ]

    results = []

    tile_groups = list(
        candidates.groupby(
            "_tile"
        )
    )

    print(
        "OSM tiles needed:",
        len(tile_groups)
    )

    for tile_number, (
        key,
        group
    ) in enumerate(
        tile_groups,
        start=1
    ):
        print()
        print(
            f"[{tile_number}/{len(tile_groups)}] "
            f"Tile {key} - {len(group)} pass candidates"
        )

        try:
            graph = (
                download_or_load_graph(
                    key,
                    group
                )
            )

        except Exception as error:
            print(
                "  SKIPPING TILE:",
                error
            )
            continue

        # Nearest-edge distances are best measured on a projected
        # graph in metres.
        projected_graph = (
            ox.project_graph(
                graph
            )
        )

        graph_crs = (
            projected_graph.graph[
                "crs"
            ]
        )

        transformer = (
            Transformer.from_crs(
                "EPSG:4326",
                graph_crs,
                always_xy=True
            )
        )

        xs, ys = transformer.transform(
            group["lon"].to_numpy(),
            group["lat"].to_numpy()
        )

        try:
            edges, distances = (
                ox.distance.nearest_edges(
                    projected_graph,
                    X=np.asarray(xs),
                    Y=np.asarray(ys),
                    return_dist=True
                )
            )

        except Exception as error:
            print(
                "  nearest_edges failed:",
                error
            )
            continue

        for (
            (_, row),
            edge,
            distance
        ) in zip(
            group.iterrows(),
            edges,
            distances
        ):
            u, v, k = edge

            attrs = (
                edge_attributes(
                    graph,
                    u,
                    v,
                    k
                )
            )

            output = row.to_dict()

            output.update(
                {
                    "road_match_method":
                        "nearest_osm_edge_from_pass_gps",

                    "segment_from_node":
                        u,

                    "segment_to_node":
                        v,

                    "segment_key":
                        k,

                    "distance_to_osm_edge_m":
                        float(
                            distance
                        ),
                }
            )

            output.update(
                attrs
            )

            results.append(
                output
            )

        print(
            "  Matched:",
            len(group),
            "passes"
        )

    if not results:
        print(
            "No candidate passes were road-linked."
        )
        return

    result_df = pd.DataFrame(
        results
    )

    # Save one per-recording output, matching the structure of the
    # slower pipeline.
    for output_name, group in (
        result_df.groupby(
            "_candidate_output_name"
        )
    ):
        output_file = (
            OUTPUT_FOLDER
            / output_name
        )

        clean_group = group.drop(
            columns=[
                "_tile",
                "_candidate_output_name",
            ],
            errors="ignore"
        )

        clean_group.to_csv(
            output_file,
            index=False
        )

    combined = result_df.drop(
        columns=[
            "_tile",
            "_candidate_output_name",
        ],
        errors="ignore"
    ).copy()

    combined.to_csv(
        COMBINED_FILE,
        index=False
    )

    print()
    print("=" * 70)
    print(
        "DONE"
    )

    print(
        "Road-linked candidate passes:",
        len(combined)
    )

    print(
        "Combined file:"
    )

    print(
        COMBINED_FILE
    )

    print()
    print(
        "Road match distance summary (metres):"
    )

    print(
        combined[
            "distance_to_osm_edge_m"
        ].describe()
    )

    if "highway" in combined.columns:
        print()
        print(
            "Passes by highway type:"
        )

        print(
            combined[
                "highway"
            ]
            .fillna(
                "Unknown"
            )
            .value_counts()
            .head(20)
        )


if __name__ == "__main__":
    main()
