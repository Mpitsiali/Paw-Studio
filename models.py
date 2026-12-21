"""Resolve public revisions in CI. Only fetch the locked files on a pod."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import shutil
import threading
import time

import requests

ROOT = Path('/workspace/pet-studio')
LOCK = Path('models.json')
REPOS = {'objects': 'IDEA-Research/grounding-dino-tiny',
         'tracker': 'facebook/sam2.1-hiera-large',
         'pose': 'Wan-AI/Wan2.2-Animate-14B',
         'pet': 'black-forest-labs/FLUX.2-klein-4B',
         'motion': 'Wan-AI/Wan2.2-Animate-14B-Diffusers'}


def resolve():
    files = []
    for key, repo in REPOS.items():
        response = requests.get(f'https://huggingface.co/api/models/{repo}?blobs=true', timeout=60)
        response.raise_for_status()
        info = response.json()
        assert not info.get('gated') and info.get('cardData', {}).get('license') == 'apache-2.0'
        for item in info['siblings']:
            name = item['rfilename']
            if key == 'pose':
                if not name.startswith('process_checkpoint/pose2d/vitpose_h_wholebody.onnx/'):
                    continue
            elif key == 'objects':
                if '/' in name or not (name.endswith('.json') or name in ('model.safetensors','vocab.txt')):
                    continue
            elif key == 'tracker':
                if name not in {'model.safetensors', 'config.json', 'preprocessor_config.json',
                                'processor_config.json', 'video_preprocessor_config.json'}:
                    continue
            elif name != 'model_index.json' and name.split('/')[0] not in {
                'scheduler', 'tokenizer', 'transformer', 'vae', 'text_encoder',
                'image_encoder', 'image_processor', 'feature_extractor'
            }:
                continue
            if '..' in Path(name).parts or name.endswith(('.bin', '.pt', '.pth')):
                continue
            url = f"https://huggingface.co/{repo}/resolve/{info['sha']}/{name}"
            digest = item.get('lfs', {}).get('sha256')
            if not digest:
                assert item['size'] < 50_000_000
                data = requests.get(url, timeout=60)
                data.raise_for_status()
                digest = hashlib.sha256(data.content).hexdigest()
            files.append([key + '/' + name, url, item['size'], digest])
        if key == 'pose':
            assert any(n.startswith('pose/') and n.endswith('/end2end.onnx') for n, *_ in files)
            continue
        if key in ('objects','tracker'):
            assert any(n == key+'/model.safetensors' for n, *_ in files)
            continue
        for part in ('transformer', 'vae', 'text_encoder'):
            assert any(n.startswith(f'{key}/{part}/') and n.endswith('.safetensors')
                       for n, *_ in files)
        biggest = max(files, key=lambda x: x[2] if x[0].startswith(key) else 0)
        with requests.get(biggest[1], headers={'Range': 'bytes=0-63'}, stream=True, timeout=60) as r:
            assert r.status_code == 206 and len(r.content) == 64
    # Check TorchVision weights on the build runner without redistributing them.
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
    for weights in (MaskRCNN_ResNet50_FPN_Weights.DEFAULT,):
        url = weights.url
        name = url.split('/')[-1]
        h = hashlib.sha256()
        size = 0
        with requests.get(url, stream=True, timeout=90) as r:
            r.raise_for_status()
            for chunk in r.iter_content(2**20):
                h.update(chunk)
                size += len(chunk)
        assert h.hexdigest().startswith(name.split('-')[-1].split('.')[0])
        files.append(['torch/hub/checkpoints/'+name, url, size, h.hexdigest()])
    total = sum(x[2] for x in files)
    print('Model bytes:', total)
    assert 50e9 < total < 115e9
    LOCK.write_text(json.dumps(files, indent=2))


def stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


def valid(path, size, digest):
    if not path.exists() or path.stat().st_size != size:
        return False
    marker = path.with_suffix(path.suffix + '.verified')
    record = json.dumps([digest, stamp(path)])
    if marker.exists() and marker.read_text() == record:
        return True
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
            return False
    marker.write_text(record)
    return True


def fetch(path, url, size, digest, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + '.part')
    for attempt in range(5):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset < size:
                headers = {'Range': f'bytes={offset}-', 'Accept-Encoding': 'identity'}
                with requests.get(url, stream=True, timeout=(15, 90), headers=headers) as r:
                    r.raise_for_status()
                    if r.status_code == 206:
                        if not r.headers['Content-Range'].startswith(f'bytes {offset}-'):
                            raise IOError('Bad resume offset')
                    else:
                        offset = 0
                    with part.open('ab' if offset else 'wb') as out:
                        for chunk in r.iter_content(2**20):
                            out.write(chunk)
                            report(out.tell())
            if part.stat().st_size < size:
                raise IOError('Incomplete file')
            with part.open('rb') as f:
                if part.stat().st_size != size or hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                    part.unlink()
                    raise IOError('Checksum failed')
            part.replace(path)
            path.with_suffix(path.suffix + '.verified').write_text(json.dumps([digest, stamp(path)]))
            report(size)
            return
        except (OSError, requests.RequestException):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def prepare(progress):
    ROOT.mkdir(parents=True, exist_ok=True)
    files = json.loads(LOCK.read_text())
    total = sum(x[2] for x in files)
    counts = {}
    guard = threading.Lock()
    pending = []
    for name, url, size, digest in files:
        path = ROOT / name
        if valid(path, size, digest):
            counts[name] = size
        else:
            pending.append((path, url, size, digest))
    needed = sum(max(0, size - (Path(str(p)+'.part').stat().st_size
                                if Path(str(p)+'.part').exists() else 0))
                 for p, _, size, _ in pending)
    free = shutil.disk_usage(ROOT).free
    if pending and free < needed + 10**9:
        raise ValueError(f'Stop the pod. Need {(needed+10**9)/1e9:.2f} GB free including reserve, '
                         f'have {free/1e9:.2f} GB. Short by {(needed+10**9-free)/1e9:.2f} GB. No downloads started.')

    def worker(entry):
        def report(n):
            with guard:
                counts[str(entry[0])] = n
                done = sum(counts.values())
                progress(f'Preparing studio · {done/1e9:.1f} of {total/1e9:.1f} GB', int(done*100/total))
        fetch(*entry, report)

    with cf.ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(worker, e) for e in pending]
        try:
            for future in cf.as_completed(futures):
                future.result()
        finally:
            for f in futures:
                f.cancel()


if __name__ == '__main__':
    resolve()
