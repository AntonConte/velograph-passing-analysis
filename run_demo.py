"""Run the portfolio pipeline using the supplied synthetic decoded CSVs."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'synthetic_data'
OUTPUT = ROOT / 'demo_output'
SCRIPTS = (
    'detect_pass_candidates_final_v2.py',
    'link_final_v2_passes_to_roads.py',
    'analyse_final_dataset.py',
    'plot_pass_detections_by_road_demo.py',
)


def main():
    files = sorted(INPUT.glob('*.csv'))
    if not files:
        raise SystemExit(f'No decoded CSV files found directly in {INPUT}.\n'
                         'Put Jamie\'s decoded journey CSVs in that folder first.')
    for name in SCRIPTS:
        if not (ROOT / name).is_file():
            raise SystemExit(f'Missing script: {name}')

    print(f'Found {len(files)} synthetic recordings.', flush=True)
    # Use a fresh working directory, so old or private Data/ outputs cannot
    # be mixed into this demonstration. Link the inputs rather than copy them.
    with tempfile.TemporaryDirectory(prefix='velograph-demo-') as directory:
        work = Path(directory)
        (work / 'synthetic_data').symlink_to(INPUT, target_is_directory=True)
        for name in SCRIPTS:
            print(f'\n=== Running {name} ===', flush=True)
            subprocess.run([sys.executable, str(ROOT / name)], cwd=work, check=True)
            if name == SCRIPTS[0]:
                candidates = work / 'Data' / 'Pass Candidates Final V2'
                missing = [p.name for p in files if not (candidates / (p.stem + '_pass_candidates.csv')).is_file()]
                if missing:
                    raise SystemExit('Detector did not produce results for: ' + ', '.join(missing))
        results = work / 'Data' / 'Final Analysis'
        if not results.is_dir():
            raise SystemExit('No final analysis outputs were produced.')
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for path in sorted(results.iterdir()):
            if path.is_file():
                shutil.copy2(path, OUTPUT / path.name)
                print(f'Saved {path.name}', flush=True)
    print(f'\nDemo complete: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
