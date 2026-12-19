from pathlib import Path
import pandas as pd


def safe_path(root, name, suffixes):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in suffixes or not path.is_file():
        raise ValueError('File not found, not allowed, or outside configured directory')
    return path


def profile_file(root, filename):
    path = safe_path(root, filename, {'.csv', '.xlsx'})
    if path.suffix.lower() == '.csv':
        df = pd.read_csv(path, nrows=10000)
    else:
        df = pd.read_excel(path, nrows=10000)
    return {'file': path.name, 'sampled_rows': len(df), 'sample_limit': 10000,
            'columns': [{'name': str(c), 'dtype': str(df[c].dtype),
                         'nulls_in_sample': int(df[c].isna().sum()),
                         'unique_in_sample': int(df[c].nunique(dropna=True))} for c in df.columns]}
