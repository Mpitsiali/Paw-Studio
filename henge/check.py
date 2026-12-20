import json
from pathlib import Path
import engine

files = json.loads(Path('files.json').read_text())
graphs = engine.examples()
used = set()
for g in graphs:
    for node in g.values():
        for key, value in node['inputs'].items():
            if isinstance(value, list):
                assert value[0] in g, value
            if isinstance(value,str) and value.endswith('.safetensors') and key != 'body_model':
                used.add(value)
assert {f.split('/',1)[1] for f in files} == used, used
assert graphs[1]['7']['inputs']['length'] == 107
print('Five graphs validated against',len(files),'weight filenames')

import numpy as np
from blend import blend
source = np.zeros((60,80,3),np.uint8)
generated = np.full_like(source,255)
mask = np.zeros((60,80),np.float32)
mask[10:50,10:65] = 1
mask[20:40,30:40] = 0
result = blend(source,generated,mask)
assert not result[mask==0].any()
assert result[22,20].min()==255
assert graphs[1]['17']['inputs']['images']==['900',0]

scene, character = graphs[1], graphs[4]
for plan, steps, prefix in [(scene,4,'vfx_edit:'),(character,8,'body_swap:')]:
    cond = plan['9']['inputs']
    assert cond['conditioning_mode']=='guide' and not cond['guide_context']
    assert cond['prompt'].startswith(prefix)
    assert plan['13']['inputs']['steps']==steps
    assert plan['14']['inputs']['latent_image']==['9',1]
    assert plan['8']['inputs']['representation']=='mask'
    assert plan['900']['inputs']['mask']==['8',1]
assert json.loads(scene['7']['inputs']['pictures'])==['test/opening.png']
assert json.loads(character['7']['inputs']['pictures'])==['test/opening.png','test/photo0.png','test/photo1.png']
assert character['9']['inputs']['guide']==['901',0]
assert 'character_swap_v1.1' in character['3']['inputs']['lora_name']
assert 'ffp_v1.0' in scene['3']['inputs']['lora_name']
