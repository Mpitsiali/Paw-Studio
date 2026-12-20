"""Image build checks. No GPU or Runpod account needed."""
import json
import inspect
import subprocess
import importlib
from pathlib import Path

import requests
import numpy as np
import engine
import server

for pipeline, required in [(engine.WanAnimatePipeline, ['mode','pose_video','motion_encode_batch_size']),
                           (engine.Flux2KleinPipeline, ['image','prompt'])]:
    assert set(required) <= inspect.signature(pipeline.__call__).parameters.keys()
files = json.loads(Path('models.json').read_text())
for name, url, *_ in files:
    if name.endswith('/model_index.json'):
        config = requests.get(url, timeout=30).json()
        for key, entry in config.items():
            if isinstance(entry, list) and entry[0]:
                assert getattr(importlib.import_module(entry[0]), entry[1])
                assert any(f[0].startswith(name.split('/')[0]+'/'+key+'/') for f in files), key
server.password = 'local-test'
client = server.app.test_client()
assert client.get('/health').status_code == 200
assert client.get('/status').status_code == 401
auth = ('studio',server.password)
assert client.get('/', auth=auth).status_code == 200
assert client.post('/activity', auth=auth).status_code == 403
assert client.post('/activity', auth=auth, headers={'X-Studio':'1'}).status_code == 204
subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=blue:s=320x240:r=12',
                '-t','1','-c:v','libx264','-f','mp4',server.folder/'source'], check=True)
assert len(engine.decode(server.folder)) == 25
masks = np.zeros((2,1,100,100))
masks[0,0,:50] = 1
masks[1,0,50:] = 1
mask = engine.select({'masks':masks}, (.3,.7))
assert mask[70,30] and not mask[30,30]
assert np.array_equal(mask, masks[1,0].astype(bool))

from unittest.mock import patch
from PIL import Image

def fake_controls(folder, size, progress):
    return {'mask_video':[Image.new('RGB', size, 'white')]*25}, [Image.new('RGB', size)]*25


np.savez(server.folder/'selection.npz', seated=True, protected=np.zeros((25,32,32),bool),
         masks=np.ones((25,32,32),bool))
with patch.object(engine, 'controls', fake_controls), patch.object(engine, 'upright'), \
     patch.object(engine, 'animate', return_value=[Image.new('RGB', (384,288))]*25):
    engine.generate(server.folder, 'Draft', server.progress)
server.state['video'] = True
response = client.get('/file/video', auth=auth, buffered=False)
assert response.status_code == 200 and server.idle.busy
assert b'ftyp' in response.data[:32]
response.close()
assert not server.idle.busy

# Exercise actual offline video inference with a temporary copy of the exact
# tracker weights. No paid GPU, uploaded media or weight redistribution.
import tempfile
from models import fetch
from tracking import video_masks

with tempfile.TemporaryDirectory() as temp:
    for name, url, size, digest in files:
        if name.startswith(('tracker/','objects/')):
            fetch(Path(temp)/name, url, size, digest, lambda n: None)
    demo = np.zeros((3,128,160,3), dtype=np.uint8)
    for i in range(len(demo)):
        demo[i,24:104,30+i*4:90+i*4] = [255,170,40]
    initial = demo[0,:,:,0] > 0
    tracked = list(video_masks(list(demo), initial, Path(temp)/'tracker', device='cpu'))
    assert len(tracked) == 3 and all(m.shape == initial.shape for m in tracked)
    assert (tracked[-1] & (demo[-1,:,:,0] > 0)).sum() > initial.sum()*.4
    print('SAM 2.1 tracked a moving object through three frames')
    import torch
    with torch.inference_mode():
        objects = engine.Objects(Path(temp), device='cpu')
        objects.boxes(demo[0])
        prop_masks = objects.segment(demo[0], [(1.,'paper',[30.,24.,90.,104.])])
        assert prop_masks.shape == (1,128,160)
        print('Foreground detection and box segmentation passed')
        del objects

from pose import WholeBody
with tempfile.TemporaryDirectory() as temp:
    from concurrent.futures import ThreadPoolExecutor
    def load_part(entry):
        name, url, size, digest = entry
        fetch(Path(temp)/name, url, size, digest, lambda n: None)

    parts = [entry for entry in files if entry[0].startswith('pose/')]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load_part, parts))
    path = Path(temp)/'pose/process_checkpoint/pose2d/vitpose_h_wholebody.onnx/end2end.onnx'
    model = WholeBody(path, gpu=False)
    joints = model(demo[0], initial)
    assert joints.shape == (133,3) and np.isfinite(joints).all()
    engine.skeleton(demo[0], initial, joints)
    print('ViTPose-H produced 133 landmarks')

# Validate the preview-to-generation handoff without running a GPU job.
class FakeSelector:
    def cuda(self):
        return self

def fake_track(frames, mask, directory):
    yield from [mask] * len(frames)

with patch.object(engine, 'detectors', return_value=FakeSelector()), \
     patch.object(engine, 'detect', return_value={'masks':masks}), \
     patch.object(engine, 'video_masks', fake_track), \
     patch.object(engine, 'WholeBody', return_value=lambda frame, mask: np.ones((133,3), np.float32)):
    objects_patch = patch.object(engine, 'Objects')
    mock_objects = objects_patch.start()
    mock_objects.return_value.protect.side_effect = lambda frame, pair: np.zeros(frame.shape[:2],bool)
    width, height = Image.open(server.folder/'001.png').size
    selection = np.ones((1,1,height,width), np.float32)
    engine.detect.return_value = {'masks':selection}
    engine.preview(server.folder, (.5,.5), server.progress)
    objects_patch.stop()
    assert (server.folder/'preview.mp4').stat().st_size > 0
    inputs, originals = engine.controls(server.folder,(384,288),server.progress)
    assert len(inputs['pose_video']) == len(originals) == 25

# A preview must be reusable without another image edit, and its pixels must
# actually reach the video writer. Supply a red edit and mock black video.
from types import SimpleNamespace
import io
import cv2
import time

server.state.update(ready=True, preview=True, clip=True, video=False)
def post_job(name, data):
    return client.post('/job/'+name, auth=auth, headers={'X-Studio':'1'},data=data)

def wait_for_job():
    for _ in range(600):
        if not server.idle.busy:
            assert not server.state['error'], server.state
            return
        time.sleep(.05)
    raise RuntimeError('Preview test timed out')

with patch.object(engine,'pet_editor') as editor, patch.object(engine,'animate') as render:
    editor.return_value = (lambda **kw: SimpleNamespace(images=[Image.new('RGB',(960,720),'red')]), [])
    render.return_value = [Image.new('RGB',(384,288),'black') for _ in range(25)]
    assert post_job('opening', {'photos':(io.BytesIO(b'test'),'photo.jpg'),'quality':'Draft'}).status_code == 202
    wait_for_job()
    assert server.state['opening']
    assert client.get('/file/opening',auth=auth).status_code == 200
    assert post_job('render', {'quality':'Draft','opening':'old'}).status_code == 409
    assert post_job('render', {'quality':'Draft','opening':server.state['opening']}).status_code == 202
    wait_for_job()
    editor.assert_called_once()
    render.assert_called_once()
    assert render.call_args.args[1]['mask_video'][0].getbbox() is None
    cap = cv2.VideoCapture(str(server.folder/'pet.mp4'))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame[144,192,2] > 230
    print('Opening preview, stale selection rejection and first-frame reuse passed')
