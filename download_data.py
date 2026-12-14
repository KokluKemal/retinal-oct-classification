"""Download the official OCTMNIST files (28 x 28 and 64 x 64) and verify their published MD5 digests."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

FILES = {'octmnist.npz': 'c68d92d5b585d8d81f7112f81e2d0842',
         'octmnist_64.npz': 'e229e9440236b774d9f0dfef9d07bdaf'}


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'data')
    args = p.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dst = args.data / name
        if dst.exists() and md5(dst) == expected:
            print('Verified', dst)
            continue
        tmp = dst.with_suffix('.download')
        urlretrieve(f'https://zenodo.org/records/10519652/files/{name}?download=1', tmp)
        if md5(tmp) != expected:
            raise ValueError(f'Checksum mismatch: {name}')
        tmp.replace(dst)
        print('Downloaded and verified', dst)
