"""Download checksum-verified LEVIR-CD archives and crop within original splits."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import time
import urllib.request
import zipfile

SOURCES = {
    'train': ('ee3a65a73d2ae88f691ff342a7124f8c8b573eb9b9ec1dd67582ebde3fa87625', 445),
    'val': ('0739bb257b0237631e58d196da6530bc82ff2eb5acb8056cd8444d2f94d058c7', 64),
    'test': ('0bdf73ebd220f392fd58dea8b6cb0e369a8d8d2f59c29827d2349178e3131287', 128),
}
# HF_ENDPOINT selects a Hugging Face mirror (e.g. https://hf-mirror.com); archives are checked by SHA256 either way.
BASE = (os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
        + '/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download(split, root):
    root.mkdir(parents=True, exist_ok=True)
    final = root / f'{split}.zip'
    expected = SOURCES[split][0]
    if final.exists():
        if sha256(final) != expected:
            raise ValueError(f'Existing archive has wrong checksum: {final}')
        return
    part = final.with_suffix('.zip.part')
    for attempt in range(4):
        try:
            offset = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(
                f'{BASE}/{split}.zip?download=true&attempt={time.time_ns()}',
                headers={'Range': f'bytes={offset}-'} if offset else {},
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                resumed = offset > 0 and response.status == 206
                if not resumed:
                    offset = 0
                total = offset + int(response.headers.get('Content-Length', 0))
                done, last = offset, time.monotonic()
                with part.open('ab' if resumed else 'wb') as out:
                    while chunk := response.read(4 * 1024 * 1024):
                        out.write(chunk)
                        done += len(chunk)
                        if time.monotonic() - last > 20:
                            print(f'{split}: {done / 1e6:.1f}/{total / 1e6:.1f} MB', flush=True)
                            last = time.monotonic()
            actual = sha256(part)
            if actual != expected:
                raise ValueError(f'{split} checksum mismatch: {actual}')
            part.replace(final)
            print(f'{split}: download and SHA256 verified', flush=True)
            return
        except Exception as exc:
            print(f'{split}: attempt {attempt + 1} failed: {exc}', flush=True)
            if attempt == 3:
                raise


def crop(split, archives, output):
    from PIL import Image
    import numpy as np

    folders = {'A': 't1', 'B': 't2', 'label': 'label'}
    target = output / split
    for folder in folders.values():
        (target / folder).mkdir(parents=True, exist_ok=True)
    manifest = []
    intermediate_label_pixels = 0
    with zipfile.ZipFile(archives / f'{split}.zip') as z:
        entries = {}
        for name in z.namelist():
            parts = PurePosixPath(name.replace('\\', '/')).parts
            if len(parts) >= 2 and parts[-2] in folders and parts[-1].lower().endswith('.png'):
                key = (parts[-2], parts[-1])
                if key in entries:
                    raise ValueError(f'Duplicate archive entry: {key}')
                entries[key] = name
        names = sorted(n for (folder, n) in entries if folder == 'label')
        if len(names) != SOURCES[split][1]:
            raise ValueError(f'{split}: expected {SOURCES[split][1]} original pairs, got {len(names)}')
        for index, name in enumerate(names):
            images = {folder: Image.open(io.BytesIO(z.read(entries[folder, name]))).convert('L' if folder == 'label' else 'RGB') for folder in folders}
            if any(im.size != (1024, 1024) for im in images.values()):
                raise ValueError(f'Unexpected image sizes: {name}')
            mask = np.asarray(images['label'])
            # A few original labels contain intermediate grayscale values.
            # Preserve them exactly. Official normalize() maps any positive value to 1.
            intermediate_label_pixels += int(((mask != 0) & (mask != 255)).sum())
            for y in range(0, 1024, 256):
                for x in range(0, 1024, 256):
                    patch_name = f'{Path(name).stem}_r{y // 256}_c{x // 256}.png'
                    for folder, image in images.items():
                        dst = target / folders[folder] / patch_name
                        if not dst.exists():
                            image.crop((x, y, x + 256, y + 256)).save(dst)
                    manifest.append({'patch': patch_name, 'source': name, 'x': x, 'y': y})
            if (index + 1) % 50 == 0:
                print(f'{split}: cropped {index + 1}/{len(names)} originals', flush=True)
    counts = {folder: len(list((target / folder).glob('*.png'))) for folder in folders.values()}
    if any(count != len(manifest) for count in counts.values()):
        raise ValueError(f'Unexpected files in output: {counts}')
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'{split}: verified {len(manifest)} patches, {counts}', flush=True)
    return {'original_pairs': len(names), 'patch_pairs': len(manifest), 'archive_sha256': SOURCES[split][0],
            'intermediate_label_pixels_preserved': intermediate_label_pixels,
            'label_policy': 'raw grayscale preserved; original Change3D normalize maps positive values to change'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archives', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--download', action='store_true')
    p.add_argument('--splits', nargs='+', choices=list(SOURCES), default=list(SOURCES))
    args = p.parse_args()
    if args.download:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda s: download(s, args.archives), args.splits))
    if args.output:
        stats = {s: crop(s, args.archives, args.output) for s in args.splits}
        args.output.mkdir(parents=True, exist_ok=True)
        metadata = args.output / 'preparation.json'
        previous = json.loads(metadata.read_text(encoding='utf-8')).get('splits', {}) if metadata.exists() else {}
        previous.update(stats)
        metadata.write_text(json.dumps({'source': BASE, 'patch_size': 256, 'splits': previous}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
