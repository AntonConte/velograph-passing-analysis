from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import pandas as pd


# ============================================================
# FINAL READABLE MAP:
# PASSING DETECTIONS PER ROAD SEGMENT
#
# Tight zoom on the main Adelaide detection area.
# No inset.
# No road labels.
# Only detected road segments are emphasised.
# ============================================================


INPUT_FILE = Path(
    "Data/Final Analysis/final_candidate_passes_cleaned.csv"
)

OSM_CACHE_FOLDER = Path(
    "Data/OSM Tile Cache"
)

OUTPUT_FILE = Path(
    "Data/Final Analysis/06_passing_detections_per_road_final.png"
)


# Tight crop around the main dense Adelaide cluster.
LON_MIN = 138.545
LON_MAX = 138.620

LAT_MIN = -34.928
LAT_MAX = -34.882


def normalise_id(value):
    if pd.isna(value):
        return None

    text = str(value)

    try:
        number = float(text)

        if number.is_integer():
            return str(int(number))

    except ValueError:
        pass

    return text


def candidate_segment_key(row):
    return (
        normalise_id(
            row["segment_from_node"]
        ),
        normalise_id(
            row["segment_to_node"]
        ),
        normalise_id(
            row["segment_key"]
        ),
    )


def graph_segment_key(
    u,
    v,
    k
):
    return (
        normalise_id(u),
        normalise_id(v),
        normalise_id(k),
    )


def fallback_geometry(
    graph,
    u,
    v
):
    try:
        return [
            (
                float(
                    graph.nodes[u]["x"]
                ),
                float(
                    graph.nodes[u]["y"]
                ),
            ),
            (
                float(
                    graph.nodes[v]["x"]
                ),
                float(
                    graph.nodes[v]["y"]
                ),
            ),
        ]

    except (
        KeyError,
        TypeError,
        ValueError,
    ):
        return None


def geometry_coordinates(
    geometry
):
    if hasattr(
        geometry,
        "coords"
    ):
        coords = list(
            geometry.coords
        )

    else:
        coords = list(
            geometry
        )

    xs = [
        point[0]
        for point in coords
    ]

    ys = [
        point[1]
        for point in coords
    ]

    return xs, ys


def geometry_in_view(
    geometry
):
    xs, ys = geometry_coordinates(
        geometry
    )

    return (
        max(xs) >= LON_MIN
        and min(xs) <= LON_MAX
        and max(ys) >= LAT_MIN
        and min(ys) <= LAT_MAX
    )


def load_osm_edges():
    graph_files = sorted(
        OSM_CACHE_FOLDER.glob(
            "*.graphml"
        )
    )

    if not graph_files:
        raise FileNotFoundError(
            f"No OSM GraphML files found in {OSM_CACHE_FOLDER}"
        )

    edge_lookup = {}
    background_edges = []

    print(
        "OSM graph tiles:",
        len(graph_files)
    )

    for index, graph_file in enumerate(
        graph_files,
        start=1
    ):
        print(
            f"[{index}/{len(graph_files)}] "
            f"{graph_file.name}"
        )

        graph = ox.load_graphml(
            graph_file
        )

        for (
            u,
            v,
            k,
            data
        ) in graph.edges(
            keys=True,
            data=True
        ):
            geometry = data.get(
                "geometry"
            )

            if geometry is None:
                geometry = fallback_geometry(
                    graph,
                    u,
                    v
                )

            if geometry is None:
                continue

            if not geometry_in_view(
                geometry
            ):
                continue

            key = graph_segment_key(
                u,
                v,
                k
            )

            edge_lookup[
                key
            ] = geometry

            reverse_key = (
                key[1],
                key[0],
                key[2]
            )

            if reverse_key not in (
                edge_lookup
            ):
                edge_lookup[
                    reverse_key
                ] = geometry

            background_edges.append(
                geometry
            )

    return (
        edge_lookup,
        background_edges
    )


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing input file: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    # Portfolio demo: automatically fit the map to the synthetic data
    # instead of using the fixed crop from the research analysis.
    global LON_MIN, LON_MAX, LAT_MIN, LAT_MAX

    if df.empty:
        raise RuntimeError("No cleaned candidate detections available to map.")

    padding = 0.01

    LON_MIN = float(df["lon"].min()) - padding
    LON_MAX = float(df["lon"].max()) + padding
    LAT_MIN = float(df["lat"].min()) - padding
    LAT_MAX = float(df["lat"].max()) + padding

    print(
        "Demo map bounds:",
        f"lon {LON_MIN:.5f} to {LON_MAX:.5f},",
        f"lat {LAT_MIN:.5f} to {LAT_MAX:.5f}"
    )

    # Keep all cleaned synthetic detections.
    df = df.copy()

    print(
        "Detections inside map area:",
        len(df)
    )

    df[
        "_segment_key"
    ] = df.apply(
        candidate_segment_key,
        axis=1
    )

    segment_counts = (
        df.groupby(
            "_segment_key"
        )
        .size()
        .rename(
            "detections"
        )
        .reset_index()
    )

    print(
        "Road segments with detections:",
        len(segment_counts)
    )

    (
        edge_lookup,
        background_edges
    ) = load_osm_edges()

    plot_rows = []

    for _, row in (
        segment_counts.iterrows()
    ):
        geometry = (
            edge_lookup.get(
                row[
                    "_segment_key"
                ]
            )
        )

        if geometry is None:
            continue

        plot_rows.append(
            {
                "detections":
                    int(
                        row[
                            "detections"
                        ]
                    ),

                "geometry":
                    geometry,
            }
        )

    if not plot_rows:
        raise RuntimeError(
            "No detected road segments matched cached OSM geometry."
        )

    counts = np.array(
        [
            row[
                "detections"
            ]
            for row in plot_rows
        ],
        dtype=float
    )

    # Prevent a tiny number of extreme segments from making
    # everything else look the same.
    scale_max = max(
        float(
            np.quantile(
                counts,
                0.95
            )
        ),
        2.0
    )

    cmap = plt.get_cmap(
        "plasma"
    )

    fig, ax = plt.subplots(
        figsize=(
            12,
            10
        )
    )

    # Very subtle surrounding road context.
    for geometry in (
        background_edges
    ):
        xs, ys = (
            geometry_coordinates(
                geometry
            )
        )

        ax.plot(
            xs,
            ys,
            linewidth=0.35,
            alpha=0.10,
            color="black",
            zorder=1
        )

    # Detection roads.
    for row in plot_rows:
        count = row[
            "detections"
        ]

        scaled = (
            min(
                count,
                scale_max
            )
            - 1
        ) / (
            scale_max
            - 1
            + 1e-9
        )

        scaled = np.clip(
            scaled,
            0,
            1
        )

        line_width = (
    0.5
    + 2.0
    * np.sqrt(scaled)
)

        xs, ys = (
            geometry_coordinates(
                row[
                    "geometry"
                ]
            )
        )

        ax.plot(
            xs,
            ys,
            linewidth=line_width,
            color=cmap(
                scaled
            ),
            alpha=0.95,
            solid_capstyle="round",
            zorder=3
        )

    normaliser = (
        plt.Normalize(
            vmin=1,
            vmax=scale_max
        )
    )

    scalar_mappable = (
        plt.cm.ScalarMappable(
            norm=normaliser,
            cmap=cmap
        )
    )

    scalar_mappable.set_array(
        []
    )

    colour_bar = fig.colorbar(
        scalar_mappable,
        ax=ax,
        fraction=0.035,
        pad=0.02
    )

    colour_bar.set_label(
        "Passing detections per road segment"
    )

    ax.set_xlim(
        LON_MIN,
        LON_MAX
    )

    ax.set_ylim(
        LAT_MIN,
        LAT_MAX
    )

    ax.set_title(
        "Passing Detections on Roads"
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

    ax.grid(
        alpha=0.08
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_FILE,
        dpi=260,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )

    print()
    print("=" * 70)
    print("DONE")
    print(
        "Final map saved to:"
    )
    print(
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()
