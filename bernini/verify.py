"""CI runs this in a fresh container with no GPU or real media."""
import io
import json
from pathlib import Path
from unittest.mock import patch
import requests
from PIL import Image
import engine
import server

server.password='test'
server.state.update(ready=True,preview=True)
client=server.app.test_client()
with patch.object(server.threading,'Thread') as launch:
    for mode in ('sample','create'):
        data=dict(quality='Draft',action='',photos=(io.BytesIO(b'test'),'photo.png'))
        result=client.post('/job/'+mode,headers={'X-Studio':'1'},auth=('studio','test'),data=data)
        assert result.status_code==202
        assert launch.call_args.kwargs['args']==(server.create,'Draft','',mode=='sample')
        server.idle.finish()
assert not engine.CACHE.exists()
for name in json.loads(Path('files.json').read_text()):
    path=engine.CACHE/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.touch()
folder=engine.COMFY/'input/test'
folder.mkdir(parents=True)
for i in range(4):
    Image.new('RGB',(64,64)).save(folder/f'photo{i}.png')
try:
    engine.detectors(cpu=True)
    for plan in engine.examples():
        reply=requests.post(engine.API+'/henge/validate',json={'prompt':plan},timeout=30)
        reply.raise_for_status()
        result=reply.json()
        assert result['valid'] and not result.get('node_errors'),result
    print('ComfyUI accepted Bernini-R tracking, 1, 4 and 2 reference graphs')
finally:
    engine.release_worker()

import sys, torch
sys.path.insert(0,'/opt/ComfyUI')
from comfy.cli_args import args
args.cpu=True
from comfy_extras.nodes_bernini import BerniniConditioning
class Stub:
    def encode(self,x):
        return tuple(x.shape)
refs={f'reference_image_{i}':torch.ones(1,32,48,3) for i in range(4)}
res=BerniniConditioning.execute([[None,{}]],[[None,{}]],Stub(),64,48,13,1,
    source_video=torch.ones(13,48,64,3),reference_images=refs)
assert res[0][0][1]['context_latents']==[(13,48,64,3)]+[(1,32,48,3)]*4
assert tuple(res[2]['samples'].shape)==(1,16,4,6,8)
print('Verified source and four independent photo streams using a stub encoder')
