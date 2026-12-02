"""Download and verify original model assets, quantization cache, and datasets."""
import hashlib
import fcntl
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]

def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    part = path.with_name(path.name + '.part')
    subprocess.run(['curl', '--fail', '--location', '--retry', '3',
                    '--connect-timeout', '20', '--max-time', '7200',
                    '--continue-at', '-', '--output', str(part), url], check=True)
    part.replace(path)

def verify(path, expected):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise RuntimeError(f'Checksum mismatch for {path}; no extraction performed')
    print('Verified:', path.name, flush=True)

def main():
    assets = json.loads((ROOT/'assets.json').read_text())['assets']
    base = 'https://github.com/DoubleV6317/tinytl-fewshot/releases/download/weights-v1/'
    sums = ROOT/'provenance'/'SHA256SUMS.txt'
    archive = ROOT/'cache'/'pretrained-cache.tar.gz'
    download(base+'SHA256SUMS.txt', sums)
    download(base+archive.name, archive)
    expected = next(line.split()[0] for line in sums.read_text().splitlines()
                    if line.split() and line.split()[-1].lstrip('*').removeprefix('./') == archive.name)
    verify(archive, expected)
    with tarfile.open(archive) as tar:
        # Only the published cache is extracted. Do not accept other destinations.
        members = tar.getmembers()
        for m in members:
            parts = Path(m.name).parts
            if not parts or parts[0] != 'cache' or '..' in parts or m.issym() or m.islnk():
                raise RuntimeError(f'Unexpected cache archive entry: {m.name}')
        tar.extractall(ROOT, members=members, filter='data')
    for item in assets:
        verify(ROOT/'cache'/item['file'], item['sha256'])
    aircraft = ROOT/'data'/'aircraft_raw'/'fgvc-aircraft-2013b.tar.gz'
    download('https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/'+aircraft.name, aircraft)
    verify(aircraft, 'e4e323d410e29f0370c81eabdcbb0e2b813acea1de22891b70b58ff41bfc9834')

if __name__ == '__main__':
    (ROOT/'provenance').mkdir(exist_ok=True)
    with (ROOT/'provenance'/'assets-download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        complete = ROOT/'provenance'/'ASSET_DOWNLOADS_COMPLETE'
        if not complete.exists():
            main()
            complete.write_text('Archive and original model SHA256 checks passed.\n')
