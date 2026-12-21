"""Paw Studio Bernini-R video editor."""
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time

import requests
import cv2
import numpy as np
import graph
from graph import examples


COMFY = Path('/opt/ComfyUI')
CACHE = Path('/workspace/henge/models')
API = 'http://127.0.0.1:8189'
worker = None


def preflight():
    import torch
    if not torch.cuda.is_available():
        raise ValueError('GPU unavailable. Stop the pod before downloading.')
    if torch.cuda.get_device_properties(0).total_memory < 44*1024**3:
        raise ValueError('Choose a GPU with 48 GB VRAM or more.')
    # Validate custom node imports before downloading, then restart after
    # installation so ComfyUI rebuilds its model filename caches.
    detectors()
    release_worker()


def detectors(cpu=False):
    global worker
    if worker and worker.poll() is None:
        return
    for name in json.loads(Path('files.json').read_text()):
        path = COMFY/'models'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_symlink():
            path.symlink_to(CACHE/name)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('RUNPOD_', 'STUDIO_'))}
    worker = subprocess.Popen([sys.executable, 'main.py', '--listen', '127.0.0.1',
        '--port', '8189', *(['--cpu'] if cpu else []), '--cache-none','--disable-all-custom-nodes', '--whitelist-custom-nodes',
        'henge', 'bfsnodes'], cwd=COMFY, env=env)
    try:
        for _ in range(180):
            if worker.poll() is not None:
                raise ValueError('Video engine exited. Stop the pod and check logs.')
            try:
                info = requests.get(API+'/object_info', timeout=5).json()
                needed = {node['class_type'] for plan in examples() for node in plan.values()}
                if needed - info.keys():
                    raise ValueError('Missing video components: '+str(sorted(needed-info.keys())))
                return
            except requests.RequestException:
                time.sleep(1)
        raise ValueError('Video engine startup timed out. Stop the pod.')
    except Exception:
        release_worker()
        raise


def release_worker():
    if worker and worker.poll() is None:
        worker.kill()
        worker.wait()


def release():
    # Keep the worker warm. The idle monitor stops the whole pod.
    pass


def execute(plan):
    detectors()
    try:
        reply = requests.post(API+'/prompt', json={'prompt':plan}, timeout=60)
        if not reply.ok:
            print(reply.text[:2000])
        reply.raise_for_status()
        key = reply.json()['prompt_id']
        while worker.poll() is None:
            time.sleep(1)
            item = requests.get(API+'/history/'+key, timeout=30).json().get(key)
            if item:
                if item['status']['status_str'] != 'success':
                    print(str(item['status'])[:2500])
                    if 'out of memory' in str(item['status']).lower():
                        raise ValueError('GPU memory ran out. Stop the pod or try a shorter Draft.')
                    raise ValueError('Could not complete this edit. Check pod logs before retrying.')
                return item['outputs']
        raise ValueError('Video worker exited. Stop the pod and check memory.')
    except Exception:
        # Never leave a detached generation running once the busy lock is released.
        release_worker()
        raise


def ff(*args):
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y',*args], check=True, timeout=120)


def probe(path):
    raw = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_frames','-of','json',path], timeout=30)
    stream = json.loads(raw)['streams'][0]
    return [int(stream[k]) for k in ('width','height','nb_frames')]


def decode(folder):
    # HengeLoadShot caches by path. Invalidate the previous clip even when
    # a new upload has the same resolution and frame count.
    release_worker()
    for base in ('input','output'):
        path = COMFY/base/folder.name
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
    clip = COMFY/'input'/folder.name/'shot.mp4'
    ff('-protocol_whitelist','file','-f','mov','-i',folder/'source','-an','-vf',
       "fps=24,scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
       '-frames:v','241','-pix_fmt','yuv420p','-c:v','libx264','-crf','15',clip)
    w,h,n = probe(clip)
    if not 12 <= n <= 240:
        raise ValueError('Choose a clip between 0.5 and 10 seconds.')
    ff('-i',clip,'-frames:v','1',folder/'001.png')
    (folder/'size').write_text(json.dumps([w,h,n]))


def dimensions(w,h,quality):
    area={'Draft':230400,'Standard':400000,'High':400000}[quality]
    scale=min(math.sqrt(area/(w*h)),1024/max(w,h))
    return tuple(max(32,round(d*scale/16)*16) for d in (w,h))


def preview(folder,point,progress):
    progress('Following the selected person',25)
    w,h,n=json.loads((folder/'size').read_text())
    width,height=dimensions(w,h,'Standard')
    result=execute(graph.tracking(folder.name,width,height,n,point,(w,h)))
    masks=[]
    for entry in result['6']['images']:
        path=COMFY/'output'/entry['subfolder']/entry['filename']
        frame=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise ValueError('Could not read the selection.')
        masks.append(frame)
        path.unlink()
    if len(masks)!=n or (masks[0]>127).mean()<.001:
        raise ValueError('Select a clearly visible person in the first frame.')
    np.save(folder/'track.npy',np.stack(masks))
    shutil.copyfile(COMFY/'output'/folder.name/'preview.mp4',folder/'preview.mp4')


def windows(total):
    """Use one diffusion window when possible. Balance longer shots with five shared frames."""
    padded=1+4*math.ceil((total-1)/4)
    count=max(1,math.ceil((padded-5)/76))
    units=(padded-5)//4
    for i in range(count):
        start=4*(i*units//count)
        end=4*((i+1)*units//count)+5
        yield start,end-start


def location(mask):
    y,x=np.where(mask>127)
    if not len(x):
        raise ValueError('Selection is hidden at a segment boundary. Try a shorter clip.')
    cx,cy=np.median(x)/mask.shape[1],np.median(y)/mask.shape[0]
    side='on the left' if cx<.36 else 'on the right' if cx>.64 else 'near the center'
    return f'{side} at the start (centered {cx:.0%} from the left and {cy:.0%} from the top)'


def blend(source,edit,mask):
    # Feather only the seam. Preserve the interior prediction, including the new background.
    mask=cv2.resize(mask,source.shape[1::-1],interpolation=cv2.INTER_NEAREST)
    if mask.max()<128:
        return source.copy()
    radius=max(2,round(min(mask.shape)*.016))
    area=cv2.dilate(mask,np.ones((radius*2+1,)*2,np.uint8))
    alpha=cv2.GaussianBlur(area,(5,5),.9).astype(np.float32)[:,:,None]/255.
    return np.rint(source*(1-alpha)+edit*alpha).astype(np.uint8)


def prepare_photos(folder,dest):
    names=[]
    for i,photo in enumerate(sorted(folder.glob('photo*'))):
        with photo.open('rb') as f:
            if f.read(3) not in (b'\xff\xd8\xff',b'\x89PN',b'RIF'):
                raise ValueError('Use JPEG, PNG or WebP photos.')
        name=f'photo{i}.png'
        ff('-protocol_whitelist','file','-i',photo,'-frames:v','1','-vf',
           "scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease",dest/name)
        names.append(name)
    return names


def generate(folder,quality,progress,action='',sample=False):
    w,h,n=json.loads((folder/'size').read_text())
    n=min(n,25) if sample else n
    width,height=dimensions(w,h,quality)
    dest=COMFY/'input'/folder.name
    output=COMFY/'output'/folder.name
    masks=np.load(folder/'track.npy',mmap_mode='r')
    progress('Preparing pet photos',5)
    photos=prepare_photos(folder,dest)
    spans=list(windows(n))
    # Resolve all positions before spending any time on diffusion.
    locations=[location(masks[start]) for start,_ in spans]
    frames=[]
    for i,(start,length) in enumerate(spans):
        progress(f'Editing part {i+1} of {len(spans)}',10+int(75*i/len(spans)))
        name='source-'+secrets.token_hex(6)+'.mp4'
        try:
            ff('-i',dest/'shot.mp4','-vf',f'trim=start_frame={start}:end_frame={start+length},setpts=PTS-STARTPTS',
               '-an','-c:v','libx264','-preset','veryfast','-crf','10',dest/name)
            rendered=output/'window.mp4'
            rendered.unlink(missing_ok=True)
            execute(graph.edit(folder.name,name,photos,width,height,length,locations[i],action,quality))
            if probe(rendered)!=[width,height,length]:
                raise ValueError('Incomplete edit. Stop the pod and check the logs.')
            cap=cv2.VideoCapture(str(rendered))
            try:
                for j in range(length):
                    ok,frame=cap.read()
                    if not ok:
                        raise ValueError('Could not read the generated video.')
                    if start+j<len(frames):
                        t=(j+1)/6
                        frames[start+j]=cv2.addWeighted(frames[start+j],1-t,frame,t,0)
                    else:
                        frames.append(frame)
            finally:
                cap.release()
        finally:
            (dest/name).unlink(missing_ok=True)
    progress('Restoring sound and surroundings',90)
    source=cv2.VideoCapture(str(dest/'shot.mp4'))
    # Remove centered padding introduced by HengeLoadShot, and align the same
    # source-space masks even when tracking and rendering resolutions differ.
    def unpad(frame):
        mh,mw=frame.shape[:2]
        scale=min(mw/w,mh/h)
        rw,rh=round(w*scale),round(h*scale)
        x,y=(mw-rw)//2,(mh-rh)//2
        return frame[y:y+rh,x:x+rw]
    try:
        for i in range(n):
            ok,original=source.read()
            if not ok:
                raise ValueError('Could not align the source video.')
            edit=cv2.resize(unpad(frames[i]),(w,h))
            if not sample and not cv2.imwrite(str(output/f'raw{i:03}.png'),edit):
                raise ValueError('Not enough temporary space.')
            if not cv2.imwrite(str(output/f'pet{i:03}.png'),blend(original,edit,unpad(masks[i]))):
                raise ValueError('Not enough temporary space.')
        for prefix,target in ([('pet','sample')] if sample else [('pet','pet'),('raw','unblended')]):
            ff('-framerate','24','-i',output/(prefix+'%03d.png'),'-protocol_whitelist','file','-f','mov',
               '-i',folder/'source','-map','0:v:0','-map','1:a:0?','-t',str(n/24),
               '-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',
               folder/(target+'.mp4'))
            if probe(folder/(target+'.mp4'))!=[w,h,n]:
                raise ValueError('Incomplete video export.')
    finally:
        source.release()
        for pattern in ('pet???.png','raw???.png'):
            for path in output.glob(pattern):
                path.unlink()
