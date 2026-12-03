"""Export a supported PPG dataset as an Azure AutoML MLTable folder."""

import argparse
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import data_loader
from config import basic_feature_keys


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--dataset',
        choices=('IPS', 'MUST'),
        default='IPS',
        help='Dataset to export (default: IPS)',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Output MLTable directory (default: exports/<dataset>_automl_mltable)',
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Use only the first N label files (MUST only)',
    )
    return parser


def main():
    args = build_parser().parse_args()
    dataset_name = args.dataset
    dataset_slug = dataset_name.lower()
    output_dir = args.output_dir or Path(f'exports/{dataset_slug}_automl_mltable')
    csv_name = f'{dataset_slug}_automl.csv'

    demographics = basic_feature_keys(dataset_name)
    dataset = data_loader.load_dataset(dataset_name, max_samples=args.max_samples)

    ppg_cols = sorted(c for c in dataset.columns if c.startswith('g') and '_ppg_' in c)
    export_df = dataset[['subject_ID', *demographics, *ppg_cols, 'target']].rename(
        columns={'target': 'glucose_mmol_l'}
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(output_dir / csv_name, index=False)
    (output_dir / 'MLTable').write_text(
        f"""$schema: https://azuremlschemas.azureedge.net/latest/MLTable.schema.json
type: mltable

paths:
  - file: ./{csv_name}

transformations:
  - read_delimited:
      delimiter: ','
      encoding: utf8
      header: all_files_same_headers
      infer_column_types: true
""",
        encoding='utf-8',
    )

    print(f'Exported {len(export_df)} {dataset_name} rows to {output_dir}')


if __name__ == '__main__':
    main()
