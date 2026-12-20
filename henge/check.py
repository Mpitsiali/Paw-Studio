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
