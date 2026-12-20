"""Offline media integration test with simulated GPU outputs."""
import json
from pathlib import Path
import tempfile
import shutil
import engine

with tempfile.TemporaryDirectory() as tmp:
    engine.COMFY = Path(tmp)
    folder = Path(tmp)/'job'
    folder.mkdir()
    for source in ['source.mp4','local-review/benchmark/01-paper.mp4','local-review/benchmark/02-flag.mp4']:
        shutil.copyfile(source,folder/'source')
        engine.decode(folder)
        inp = Path(tmp)/'input/job'
        out = Path(tmp)/'output/job'
        def fake(plan):
            if '47' in plan:
                shutil.copyfile(inp/'first.png',out/'still.png')
                return {'47':{'images':[{'subfolder':'job','filename':'still.png'}]}}
            for node in plan.values():
                if node['class_type']=='HengeSaveVideo':
                    shutil.copyfile(inp/'shot.mp4',Path(tmp)/'output'/node['inputs']['filename'])
        engine.execute = fake
        engine.preview(folder,[.48,.33],print)
        shutil.copyfile('animal.jpg',folder/'photo0')
        engine.generate(folder,'Draft',print)
        assert engine.probe(folder/'pet.mp4') == json.loads((folder/'size').read_text())
        print(source,engine.probe(folder/'pet.mp4'))
