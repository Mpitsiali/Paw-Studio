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
print('Three graphs validated against',len(files),'weight filenames')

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
