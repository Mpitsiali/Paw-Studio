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
    for source in ['local-review/flag-81.mp4','source.mp4','local-review/benchmark/01-paper.mp4','local-review/benchmark/02-flag.mp4']:
        shutil.copyfile(source,folder/'source')
        engine.decode(folder)
        inp = Path(tmp)/'input/job'
        out = Path(tmp)/'output/job'
        seeds = []
        def fake(plan):
            if '47' in plan and plan['47']['class_type']=='SaveImage':
                seeds.append(plan['44']['inputs']['noise_seed'])
                shutil.copyfile(inp/'photo0.png',out/'still.png')
                return {'47':{'images':[{'subfolder':'job','filename':'still.png'}]}}
            for node in plan.values():
                if node['class_type']=='HengeSaveVideo':
                    engine.ff('-i',inp/'shot.mp4','-frames:v',str(node['inputs']['trim_frames']),
                              '-c:v','libx264',Path(tmp)/'output'/node['inputs']['filename'])
            if '7' in plan and plan['7']['class_type']=='SaveImage':
                import numpy as np
                mask = np.zeros((400,544),np.uint8)
                mask[60:300,170:380] = 255
                engine.cv2.imwrite(str(out/'mask.png'),mask)
                return {'7':{'images':[{'subfolder':'job','filename':'mask.png'}]}}
        engine.execute = fake
        engine.preview(folder,[.48,.33],print)
        shutil.copyfile('animal.jpg',folder/'photo0')
        engine.generate(folder,'Draft',print,'character')
        engine.generate(folder,'Draft',print,'character',use_opening=True,sample=True)
        assert len(seeds)==1
        assert engine.probe(folder/'sample.mp4')[2]==13
        assert engine.probe(folder/'unblended.mp4')==engine.probe(folder/'pet.mp4')
        assert engine.probe(folder/'pet.mp4') == json.loads((folder/'size').read_text())
        print(source,engine.probe(folder/'pet.mp4'))
