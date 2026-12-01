"""Verify cropped pixels against source archives, including image-mask alignment."""
import argparse
import io
import json
from pathlib import Path
import random
import zipfile

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archives', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    checks = {}
    for split, expected in [('train', 7120), ('val', 1024), ('test', 2048)]:
        rows = json.loads((args.data / split / 'manifest.json').read_text())
        assert len(rows) == expected, (split, len(rows))
        names = {row['patch'] for row in rows}
        for folder in ['t1', 't2', 'label']:
            assert {p.name for p in (args.data / split / folder).glob('*.png')} == names
        sample = random.Random(4321).sample(rows, 8)
        with zipfile.ZipFile(args.archives / f'{split}.zip') as archive:
            index = {(Path(n).parent.name, Path(n).name): n for n in archive.namelist() if n.endswith('.png')}
            for row in sample:
                for src, dst in [('A', 't1'), ('B', 't2'), ('label', 'label')]:
                    image = Image.open(io.BytesIO(archive.read(index[src, row['source']]))).convert('L' if src == 'label' else 'RGB')
                    reference = np.asarray(image)[row['y']:row['y'] + 256, row['x']:row['x'] + 256]
                    actual = np.asarray(Image.open(args.data / split / dst / row['patch']))
                    assert np.array_equal(actual, reference), (split, row['patch'], dst)
        checks[split] = {'pairs': expected, 'pixel_exact_triplets_checked': len(sample)}
        print(f'{split}: paired filenames and sampled crop pixels verified', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'status': 'passed', 'splits': checks}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
