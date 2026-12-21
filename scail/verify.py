"""Run only in an empty disposable CI container. Validate graphs without weights."""
import json
from pathlib import Path
import requests
from PIL import Image
import engine

# Check the studio before ComfyUI adds its own server.py to the import path.
import server
from unittest.mock import patch
server.password = 'test'
server.state.update(ready=True,preview=True,opening='character-test')
client = server.app.test_client()
fields = dict(quality='Draft',action='a'*500,opening='character-test')
headers = {'X-Studio':'1'}
with patch.object(server.threading,'Thread') as launch:
    result = client.post('/job/sample',headers=headers,auth=('studio','test'),data=fields)
    assert result.status_code==202, result.status_code
    assert launch.call_args.kwargs['args']==(server.sample,'Draft','character',fields['action'])
    server.idle.finish()
    fields['opening']='expired'
    assert client.post('/job/sample',headers=headers,auth=('studio','test'),data=fields).status_code==409
print('Preview binding and stale request rejection passed')

assert not engine.CACHE.exists()
for name in json.loads(Path('files.json').read_text()):
    path = engine.CACHE/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.touch()
folder = engine.COMFY/'input/test'
folder.mkdir(parents=True)
for name in ('first','guide','photo0','photo1','photo2','photo3','opening'):
    Image.new('RGB',(64,64)).save(folder/(name+'.png'))
try:
    engine.detectors(cpu=True)
    short = engine.shot('test',[720,536,13],[.5,.4],'Draft')
    for plan in engine.examples()+[engine.motion('test',short,'','opening.png')]:
        reply = requests.post(engine.API+'/henge/validate',json={'prompt':plan},timeout=30)
        reply.raise_for_status()
        result = reply.json()
        assert result['valid'] and not result.get('node_errors'), result
    print('ComfyUI accepted all graphs including the short test')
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

# Use real SAM3 bit packing and synthetic tracks without running inference.
sys.path.insert(0,'/opt/ComfyUI')
from comfy.cli_args import args
args.cpu = True
from comfy.ldm.sam3.tracker import pack_masks
from silhouette import PawSilhouette
base = torch.zeros(3,128,160)
base[:2,40:110,35:105] = 1
tracks = torch.zeros(3,2,128,160)
tracks[:,0,:30,70:100] = 1
tracks[:,1,30:110,35:105] = 1
protected = torch.zeros_like(base,dtype=torch.bool)
protected[1,:40] = True
out, = PawSilhouette().apply(base,{'paw_protected':protected},{'packed_masks':pack_masks(tracks)})
assert out[0,32,40] and not out[0,16,80]
assert torch.equal(out[1:],base[1:])
assert torch.equal(PawSilhouette().apply(base,{},{} )[0],base)
print('Packed SAM tracks, second animal and protected foreground passed')

from finish import PawMotionGuide
source = torch.rand(3,128,160,3)
guide, = PawMotionGuide().apply(source,base,{1:base})
assert torch.equal(guide[base==0],source[base==0])
assert guide[0,60:90,50:90].std()<source[0,60:90,50:90].std()
assert torch.equal(PawMotionGuide().apply(source,base,{})[0],source)
print('Motion guide boundaries, clothing suppression and fallback passed')

# A second animal elsewhere in the scene must never control this performer.
import paw_masks
paw_masks._render_mask_as_identity = lambda mask, bg: mask
paw_masks._render_colored_masks = lambda detail, bg: detail
room = torch.ones(1,128,160,3)
photo = torch.ones_like(room)
detail = torch.zeros_like(photo)
detail[:,30:85,65:90,2] = 1
animals = {'packed_masks':pack_masks(tracks[:1])}
_,labels,views,clip = paw_masks.PawMotionMasks().make(base,animals,room,photo,detail)
assert labels.shape==views.shape==(2,128,160,3)
assert labels[0,60,55,2]==1 and not labels[0,10,75].any()
assert not views[0,10,75].any() and views[0,60,55].all()
assert clip.shape[1]==clip.shape[2] and clip.max()==1
for bad in (tracks[:1,:1],tracks[:1,1:].repeat(1,2,1,1)):
    try:
        paw_masks.isolate(base,{'packed_masks':pack_masks(bad)},room)
    except ValueError:
        continue
    raise AssertionError('Off-target or ambiguous reference was accepted')
print('Scene placement, background exclusion and ambiguous animal checks passed')
