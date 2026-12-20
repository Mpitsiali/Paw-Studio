"""Run only in an empty disposable CI container. Validate graphs without weights."""
import json
from pathlib import Path
import requests
from PIL import Image
import engine

assert not engine.CACHE.exists()
for name in json.loads(Path('files.json').read_text()):
    path = engine.CACHE/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.touch()
folder = engine.COMFY/'input/test'
folder.mkdir(parents=True)
for name in ('first','photo0','photo1','opening'):
    Image.new('RGB',(64,64)).save(folder/(name+'.png'))
try:
    engine.detectors(cpu=True)
    for plan in engine.examples():
        reply = requests.post(engine.API+'/henge/validate',json={'prompt':plan},timeout=30)
        reply.raise_for_status()
        result = reply.json()
        assert result['valid'] and not result.get('node_errors'), result
    print('ComfyUI accepted all three motion graphs')
finally:
    engine.release_worker()
