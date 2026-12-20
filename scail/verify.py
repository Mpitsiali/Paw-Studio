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

# Exercise the exact custom node installed in the container with synthetic masks.
import sys, types, torch
sys.modules['comfy_extras.nodes_scail'] = types.SimpleNamespace(
    _render_mask_as_identity=None, _render_colored_masks=None)
sys.path.insert(0,'/app/backend/comfy_nodes/henge')
from paw_masks import reference_views
primary = torch.ones(1,64,96,3)
mask = torch.zeros_like(primary)
mask[:,10:55,30:65,2] = 1
for h,w in ((35,150),(150,35),(50,50)):
    photo = torch.ones(1,h,w,3)
    detail = torch.zeros_like(photo)
    assert reference_views(primary,mask,photo,detail)[0].shape==primary.shape
    detail[:,4:-4,4:-4,2] = 1
    views, masks = reference_views(primary,mask,photo,detail)
    assert views.shape==masks.shape==(2,64,96,3)
    assert torch.equal(views[0],primary[0]) and torch.equal(masks[0],mask[0])
    assert masks[1,:,:,2].any() and not masks[1,:,:,:2].any()
    assert torch.all(views[1][masks[1,:,:,2]>.5]>.99)
print('Reference alignment and single-view fallback passed')

from finish import PawFinish
source = torch.full((5,160,240,3),.4)
generated = source.clone()-.04
generated[:,50:110,80:160] = .15
mask = torch.zeros(5,160,240)
mask[:,50:110,80:160] = 1
mask[:,50:75,100:104] = 0
mask[4] = 0
out, = PawFinish().apply(source,generated,mask)
assert torch.equal(out[mask==0],source[mask==0])
assert .17 < out[1,70,120,0] < .19
assert .17 < out[2,51,120,0] < .19
assert .20 < out[2,50,120,0] < .35
print('Foreground exposure, edge width, protected objects and occlusion passed')
