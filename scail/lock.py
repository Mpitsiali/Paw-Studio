"""Resolve LFS metadata once during CI, without downloading any weights."""
import json
from pathlib import Path
import re
import urllib.request


def resolve(files):
    repos = {}
    result = []
    for name, url in files.items():
        repo, filename = url.removeprefix('https://huggingface.co/').split('/resolve/main/')
        if repo not in repos:
            with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}?blobs=true', timeout=60) as response:
                repos[repo] = json.load(response)
        meta = repos[repo]
        entry = next(s for s in meta['siblings'] if s['rfilename'] == filename)
        digest = entry['lfs']['sha256']
        assert re.fullmatch('[a-f0-9]{64}', digest) and entry['size'] > 0
        result.append([name, url.replace('/resolve/main/', '/resolve/'+meta['sha']+'/'), entry['size'], digest])
    return result


if __name__ == '__main__':
    locked = resolve(json.loads(Path('files.json').read_text()))
    print('Additional GB for existing Henge users',sum(x[2] for x in locked if any(key in x[0] for key in ('wan2.1','Wan2_1','lightx2v','umt5','clip_vision')))/1e9)
    print('Persistent GB', sum(x[2] for x in locked)/1e9)
    assert sum(x[2] for x in locked) < 115e9
    Path('models.json').write_text(json.dumps(locked, indent=2))
