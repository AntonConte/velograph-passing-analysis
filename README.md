# Velograph – Cyclist Passing-Event Analysis

A Python-based sensor-processing and geospatial analysis pipeline developed to support cyclist-safety research.

## Overview

This project processes decoded Velograph cycling recordings to identify candidate vehicle-passing events using paired LiDAR sensors, align events with GPS observations, and associate them with OpenStreetMap road infrastructure.

Developed as a university research project under the supervision of Jamie Mackenzie. For more information, see: https://velograph.app/

The Velograph hardware and binary-file decoder existed prior to this project. My contribution begins at the decoded recording stage.

## Features

- Pattern-based dual-LiDAR passing-event detection
- Sensor noise filtering and dropout handling
- Robust passing-distance estimation
- LiDAR and GPS timestamp alignment
- OpenStreetMap road-network matching
- Geographic and road-matching quality control
- Statistical analysis and spatial visualisation
- Cached road networks to reduce repeated API requests

## Processing Pipeline

Decoded CSV recordings → Candidate event detection → GPS alignment → Road-network matching → Quality control → Statistical analysis and visualisation

## Synthetic Demonstration

The demonstration uses synthetic Velograph recordings provided by Jamie Mackenzie. No original research participant recordings are included.

| Metric | Result |
|---|---:|
| Candidate detections | 8,819 |
| Successfully road-linked candidates | 8,133 |
| Final quality-controlled candidates | 8,133 |
| Road-linking completion | 92.2% |
| Median GPS-to-road distance | 0.199 m |
| Mean candidate distance | 745.66 mm |
| Median candidate distance | 737 mm |

Some candidates could not be road-linked during processing, which involved public OpenStreetMap API availability issues.

### Spatial Visualisation

![Synthetic candidate passing-event map](demo_output/06_passing_detections_per_road_final.png)

Map data © OpenStreetMap contributors.

### Passing-Distance Distribution

![Passing-distance distribution](demo_output/01_passing_distance_histogram.png)

### Road-Type Analysis

![Candidate events by road type](demo_output/02_candidate_counts_by_road_type.png)

![Passing distances by road type](demo_output/03_passing_distance_by_road_type.png)

## Technologies

Python, NumPy, Pandas, Matplotlib, OSMnx, GeoPandas, OpenStreetMap, Git and uv.

## Running the Project

Install dependencies:

`uv sync`

Place the synthetic decoded journey CSV files inside `synthetic_data/`.

Run the processing stages in order:

`uv run python detect_pass_candidates_final_v2.py`

`uv run python link_final_v2_passes_to_roads.py`

`uv run python analyse_final_dataset.py`

`uv run python plot_pass_detections_by_road_demo.py`

Generated analysis outputs are saved under `Data/Final Analysis/`.

The initial road-network download requires internet access. Previously downloaded road networks are cached for subsequent runs.

## Limitations

- Candidate detections are not independently verified vehicle overtakes.
- Nearest-edge road matching may introduce road-assignment errors.
- Raw detection counts are not exposure-normalised and should not be interpreted as road risk.
- Synthetic demonstration results are not empirical cyclist-safety findings.

## Data and Attribution

The synthetic demonstration dataset was provided by Jamie Mackenzie. Original participant data and the pre-existing binary-file decoder are excluded from this repository.
