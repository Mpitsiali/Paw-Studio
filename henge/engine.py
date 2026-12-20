"""Private Paw Studio adapter for the pinned Henge graph builder."""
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
from blend import blend

sys.path.append('/app/backend')
import workflows as graph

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
        '--port', '8189', *(['--cpu'] if cpu else []), '--disable-all-custom-nodes', '--whitelist-custom-nodes',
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
                    raise ValueError('Could not complete this shot. Check pod logs before retrying.')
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


def shot(name, size, point, quality):
    w,h,n = size
    scale = math.sqrt({'Draft':230400,'Standard':409600,'High':614400}[quality]/(w*h))
    width,height = [max(32,32*round(x*scale/32)) for x in (w,h)]
    anchor = dict(x=point[0],y=point[1],frame_width=w,frame_height=h,time_seconds=0.)
    return dict(video=name+'/shot.mp4',width=width,height=height,length=graph.grid_frames(n),
        trim_frames=n,bindings=[dict(id='speaker',label='speaker',color='green',hex='#00ff00',
        picture_slots=[1],anchors=[anchor])],source_kind='human',segment_start=0.,
        preserve_objects=['microphone','sheet of paper','flag'])


def settings(folder, quality):
    return shot(folder.name,json.loads((folder/'size').read_text()),
                json.loads((folder/'point').read_text()),quality)


def tracking(params, filename):
    plan = graph.mask_preview_graph(**params, mask={}, filename=filename)
    plan['5'] = graph.node('MaskToImage',mask=['2',1])
    plan['6'] = graph.node('ImageFromBatch',image=['5',0],batch_index=0,length=1)
    plan['7'] = graph.node('SaveImage',images=['6',0],filename_prefix=filename[:-4]+'_mask')
    return plan


def preview(folder, point, progress):
    (folder/'point').write_text(json.dumps(point))
    progress('Following the selected person',25)
    filename = folder.name+'/preview.mp4'
    result = execute(tracking(settings(folder,'Draft'), filename))
    entry = result['7']['images'][0]
    shutil.copyfile(COMFY/'output'/entry['subfolder']/entry['filename'], folder/'mask.png')
    shutil.copyfile(COMFY/'output'/filename,folder/'preview.mp4')


def still(name, count, point):
    position = f'{point[0]*100:.0f}% from the left and {point[1]*100:.0f}% from the top'
    instruction = (f'Edit image 1. Replace only the person at {position} with the pet in the other photos. '
        'Give the pet a compact upright animal body with natural fur and forepaws matching the pose. '
        'Keep exact muzzle markings, whiskers, ear shape, chest patch and paw colors. No clothing or human hands. Match scene lighting. Keep the camera, '
        'other people, background, microphones and handheld objects unchanged.')
    return graph.klein_graph(name+'/first.png',[f'{name}/photo{i}.png' for i in range(count)],
                             instruction,secrets.randbits(32),prefix=name+'/pet')


def prepare_opening(folder, progress):
    progress('Placing your pet in the scene',18)
    dest = COMFY/'input'/folder.name
    shutil.copyfile(folder/'001.png',dest/'first.png')
    photos = sorted(folder.glob('photo*'))
    for i,photo in enumerate(photos):
        if photo.read_bytes()[:3] not in (b'\xff\xd8\xff',b'\x89PN',b'RIF'):
            raise ValueError('Use JPEG, PNG or WebP photos.')
        ff('-protocol_whitelist','file','-i',photo,'-frames:v','1','-vf',
           "scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease",dest/f'photo{i}.png')
    result = execute(still(folder.name,len(photos),json.loads((folder/'point').read_text())))
    image = result['47']['images'][0]
    first = cv2.imread(str(folder/'001.png'))
    edit = cv2.imread(str(COMFY/'output'/image['subfolder']/image['filename']))
    mask = cv2.imread(str(folder/'mask.png'),cv2.IMREAD_GRAYSCALE)
    h,w = first.shape[:2]
    mh,mw = mask.shape
    scale = min(mw/w,mh/h)
    x,y = round((mw-w*scale)/2),round((mh-h*scale)/2)
    mask = mask[y:mh-y,x:mw-x]/255.
    if mask.mean()<.002:
        raise ValueError('Select the person again. The first frame needs a visible subject.')
    if not cv2.imwrite(str(dest/'opening.png'),blend(first,edit,mask)):
        raise ValueError('Could not save preview.')
    shutil.copyfile(dest/'opening.png',folder/'opening.png')


def motion(name, params):
    ref = name+'/opening.png'
    plan = graph.h3_graph(**params,refs=[ref],first_frame=ref,profile='motion_tara',
        prompt=('motion_transfer: Replace the selected performer in <Video 1> with the upright pet '
                'shown in <Picture 1>. Follow the exact gestures, timing and head motion. Keep fur '
                'markings, muzzle and chest consistent. Move the mouth with speech. Forepaws grip objects '
                'where the hands do. Keep the pet hidden when a foreground object covers it. Preserve '
                'the paper, flag, microphones, other '
                'people, background and camera movement. Objects pass naturally in front of the pet.'),
        seed=secrets.randbits(32),steps=4,representation='mask',conditioning_mode='tara',turbo='dmad4')


    plan['900'] = graph.node('PawComposite',source=['7',0],generated=plan['17']['inputs']['images'],mask=['8',1])
    plan['17']['inputs']['images'] = ['900',0]
    del plan['18']
    return plan


def examples():
    params = shot('test',[720,536,107],[.5,.4],'Draft')
    return [still('test',2,[.5,.4]),motion('test',params),
            tracking(params,'test/preview.mp4')]


def generate(folder, quality, progress, use_opening=False):
    if not use_opening:
        prepare_opening(folder,progress)
    progress('Transferring movement',45)
    params = settings(folder,quality)
    execute(motion(folder.name,params))
    progress('Restoring sound',95)
    rendered = COMFY/'output'/folder.name/'shot_result.mp4'
    if probe(rendered)[2] != params['trim_frames']:
        raise ValueError('Incomplete video. Check pod logs.')
    ff('-i',rendered,'-protocol_whitelist','file','-f','mov','-i',folder/'source',
       '-map','0:v:0','-map','1:a:0?','-c:v','copy','-c:a','aac','-t',str(params['trim_frames']/24),
       '-movflags','+faststart',folder/'pet.mp4')
