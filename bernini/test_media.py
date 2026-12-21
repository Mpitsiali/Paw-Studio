"""Exercise FFmpeg, timing, masks and rolling windows without model inference."""
import tempfile
import json
from pathlib import Path
import cv2
import numpy as np
import engine
import shutil
import subprocess
from unittest.mock import patch


def check():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        job=root/'job'
        job.mkdir()
        dest=root/'input/job'
        out=root/'output/job'
        calls=[]
        def fake(plan):
            source=plan['1']['inputs']
            w,h,n=(source[k] for k in ('width','height','length'))
            if '17' not in plan:
                mask=np.zeros((h,w),np.uint8)
                mask[h//4:3*h//4,w//4:3*w//4]=255
                entries=[]
                for i in range(n):
                    file=f'm{i}.png'
                    cv2.imwrite(str(out/file),mask)
                    entries.append(dict(subfolder='job',filename=file))
                shutil.copyfile(dest/'shot.mp4',out/'preview.mp4')
                return {'6':{'images':entries}}
            calls.append(n)
            engine.ff('-i',root/'input'/source['video'],'-vf',
                      f'scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,tpad=stop_mode=clone:stop=4',
                      '-frames:v',str(n),'-c:v','libx264',out/'window.mp4')
        with patch.object(engine,'COMFY',root),patch.object(engine,'execute',fake):
            for w,h,n in [(270,480,12),(720,536,81),(480,270,120),(256,256,240)]:
                engine.ff('-f','lavfi','-i',f'testsrc2=size={w}x{h}:rate=24','-f','lavfi','-i','sine=frequency=300',
                          '-t',str(n/24),'-c:v','libx264','-c:a','aac','-f','mp4',job/'source')
                engine.decode(job)
                engine.preview(job,[.5,.4],lambda *a:None)
                cv2.imwrite(str(job/'picture.png'),np.zeros((64,64,3),np.uint8))
                shutil.copyfile(job/'picture.png',job/'photo0')
                for sample in (True,False):
                    calls.clear()
                    engine.generate(job,'Draft',lambda *a:None,sample=sample)
                    count=min(n,25) if sample else n
                    assert calls==[length for _,length in engine.windows(count)]
                    for file in (['sample'] if sample else ['pet','unblended']):
                        path=job/(file+'.mp4')
                        assert engine.probe(path)==[w,h,count],engine.probe(path)
                        durations=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=duration','-of','json',path]))['streams']
                        assert len(durations)==2 and all(abs(float(d['duration'])-count/24)<.05 for d in durations),durations
                print('Media round trip passed',w,h,n)


if __name__=='__main__':
    check()
