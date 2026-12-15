from pathlib import Path
from urllib.request import urlopen
from io import BytesIO
from zipfile import ZipFile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
URL = 'https://archive.ics.uci.edu/static/public/146/statlog+landsat+satellite.zip'
FEATURES = [f'p{p}_b{b}' for p in range(1, 10) for b in range(1, 5)]
CENTRAL = FEATURES[16:20]
LABELS = {1, 2, 3, 4, 5, 7}

def load(path, expected_rows=None):
    df = pd.read_csv(path, sep=r'\s+', header=None)
    if df.shape[1] != 37 or (expected_rows is not None and len(df) != expected_rows):
        raise ValueError('Unexpected dataset dimensions')
    df.columns = FEATURES + ['label']
    if df.isna().any().any() or not df[FEATURES].apply(lambda s: s.between(0,255).all()).all():
        raise ValueError('Invalid spectral values')
    if not set(df.label).issubset(LABELS):
        raise ValueError('Unexpected class label')
    return df

def download():
    DATA.mkdir(exist_ok=True)
    with urlopen(URL, timeout=60) as response:
        payload = response.read()
    with ZipFile(BytesIO(payload)) as z:
        for name, rows in [('sat.trn',4435),('sat.tst',2000)]:
            matches = [n for n in z.namelist() if Path(n).name == name]
            if len(matches) != 1:
                raise ValueError(f'Expected one archive member: {name}')
            raw = z.read(matches[0])
            load(BytesIO(raw), rows)
            (DATA/name).write_bytes(raw)

if __name__ == '__main__':
    download()
