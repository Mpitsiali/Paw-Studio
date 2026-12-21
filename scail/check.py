import json
from pathlib import Path
import engine

files = json.loads(Path('files.json').read_text())
used = set()
for g in engine.examples():
    for node in g.values():
        for key,value in node['inputs'].items():
            if isinstance(value,list):
                assert value[0] in g,value
            if isinstance(value,str) and value.endswith('.safetensors') and key!='body_model':
                used.add(value)
assert {f.split('/',1)[1] for f in files} == used,used
for frames in range(12,241):
    n = engine.shot('test',[720,536,frames],[.5,.4],'Draft')['length']
    assert frames<=n<frames+4
    indices = []
    for offset,length,overlap in engine.windows(n):
        assert length<=81 and length%4==1 and offset==len(indices)
        indices.extend(range(offset,offset+length-overlap))
    assert indices == list(range(n))
print('All clip lengths and weight names passed')

for node in engine.examples()[-1].values():
    if node['class_type']=='WanSCAILToVideo':
        assert node['inputs']['reference_image']==['9',2]
        assert node['inputs']['reference_image_mask']==['9',1]
        assert node['inputs']['pose_video']==['22',0]

plan = engine.examples()[-1]
assert plan['33']['inputs']['images'] == plan['30']['inputs']['images']
assert plan['31']['inputs']['mask'] == ['34',0]
assert plan['9']['inputs']['subject'] == ['2',1]

assert plan['22']['inputs']['source']==['1',0]
assert plan['31']['inputs']['source']==['1',0]
sample = engine.motion('test',engine.shot('test',[720,536,85],[.5,.4],'Draft'),
                       'A black tuxedo cat raises a flag.','opening.png')
assert 'black and white cat raises a flag' in sample['16']['inputs']['text']
assert 'tuxedo' not in sample['16']['inputs']['text']

assert plan['19']['inputs']['image']==['9',3]
assert plan['9']['inputs']['plate']==['23',0]
assert 'lectern' in plan['2']['inputs']['preserve_objects']
assert 'relight' in plan['15a']['inputs']['lora_name']
assert 'T2V' in plan['12']['inputs']['lora_name']
assert [n['inputs']['seed'] for n in plan.values() if n['class_type']=='KSampler']==[703,784]
