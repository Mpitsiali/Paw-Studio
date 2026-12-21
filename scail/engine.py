"""Private Paw Studio adapter for the pinned Henge graph builder."""
import json
import math
import hashlib
from scene import place
import re
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time

import requests
import cv2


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


def shot(name, size, point, quality):
    w,h,n = size
    scale = math.sqrt({'Draft':350000,'Standard':500000,'High':670000}[quality]/(w*h))
    width,height = [max(32,32*round(x*scale/32)) for x in (w,h)]
    anchor = dict(x=point[0],y=point[1],frame_width=w,frame_height=h,time_seconds=0.)
    return dict(video=name+'/shot.mp4',width=width,height=height,length=1+4*math.ceil((n-1)/4),
        trim_frames=n,bindings=[dict(id='speaker',label='speaker',color='green',hex='#00ff00',
        picture_slots=[1],anchors=[anchor])],source_kind='human',segment_start=0.,
        preserve_objects=['microphone','sheet of paper','flag','lectern'])


def settings(folder, quality):
    return shot(folder.name,json.loads((folder/'size').read_text()),
                json.loads((folder/'point').read_text()),quality)


def tracking(params, filename):
    plan = graph.mask_preview_graph(**params, mask={'expand':8,'temporal_expand':0}, filename=filename)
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


def background(name):
    return graph.klein_graph(name+'/marked.png',[],
        'Remove the gray silhouette completely. Reconstruct the empty background behind it. '
        'Continue the existing textures and furniture. Preserve the framing, other people, '
        'foreground objects, colors and camera lighting.',701,prefix=name+'/clean')


def still(name, count, attempt=0):
    return graph.klein_graph(name+'/layout.png',[f'{name}/photo{i}.png' for i in range(count)],
        'Edit the first video frame. Replace only the small gray figure with the animal in the '
        'other photos. Keep the gray figure’s compact size, position, pose and paw contacts. '
        'One realistic upright animal with a short neck, narrow furry chest, small paws, '
        'natural ears and whiskers. Match the pet’s muzzle, bib and toe markings exactly. '
        'Keep the original foreground objects in front. Match the scene lighting, shadows, '
        'color cast and camera focus. Preserve the existing framing and background.',
        702+attempt,prefix=name+'/pet')


def prepare_opening(folder, progress, method):
    progress('Preparing the scene',18)
    dest = COMFY/'input'/folder.name
    for old in dest.glob('photo*.png'):
        old.unlink()
    photos = sorted(folder.glob('photo*'))
    for i,photo in enumerate(photos):
        if photo.read_bytes()[:3] not in (b'\xff\xd8\xff',b'\x89PN',b'RIF'):
            raise ValueError('Use JPEG, PNG or WebP photos.')
        ff('-protocol_whitelist','file','-i',photo,'-frames:v','1','-vf',
           "scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease",dest/f'photo{i}.png')
    first = cv2.imread(str(folder/'001.png'))
    mask = cv2.imread(str(folder/'mask.png'),cv2.IMREAD_GRAYSCALE)
    h,w = first.shape[:2]
    mh,mw = mask.shape
    scale = min(mw/w,mh/h)
    x,y = round((mw-w*scale)/2),round((mh-h*scale)/2)
    mask = mask[y:mh-y,x:mw-x]/255.
    if mask.mean()<.002:
        raise ValueError('Select the person again. The first frame needs a visible subject.')
    def render(plan):
        image = execute(plan)['47']['images'][0]
        result = cv2.imread(str(COMFY/'output'/image['subfolder']/image['filename']))
        if result is None:
            raise ValueError('Could not read the generated preview.')
        return result

    key = hashlib.sha256(first.tobytes()+mask.tobytes()).hexdigest()
    cached = dest/('clean-'+key+'.png')
    clean = cv2.imread(str(cached)) if cached.exists() else None
    if clean is None:
        progress('Rebuilding the background',23)
        if not cv2.imwrite(str(dest/'marked.png'),place(first,mask)):
            raise ValueError('Could not prepare the background.')
        clean = render(background(folder.name))
        cv2.imwrite(str(cached),clean)
    layout,plate,inside = place(first,mask,clean)
    if not (cv2.imwrite(str(dest/'layout.png'),layout) and cv2.imwrite(str(dest/'plate.png'),plate)):
        raise ValueError('Could not prepare the scene.')
    progress('Placing your pet in the scene',34)
    version = dest/'preview-seed.json'
    identity = hashlib.sha256(key.encode()+b''.join(p.read_bytes() for p in photos)).hexdigest()
    prior = json.loads(version.read_text()) if version.exists() else {}
    attempt = prior.get(identity,-1)+1
    prediction = render(still(folder.name,len(photos),attempt))
    edit = cv2.resize(plate,prediction.shape[1::-1])
    selected = cv2.resize(inside.astype('uint8'),prediction.shape[1::-1],interpolation=cv2.INTER_NEAREST)>0
    edit[selected] = prediction[selected]
    version.write_text(json.dumps({identity:attempt}))
    if not cv2.imwrite(str(dest/'opening.png'),edit):
        raise ValueError('Could not save preview.')
    shutil.copyfile(dest/'opening.png',folder/'opening.png')


def windows(total):
    """81 frames per shot with 5 shared frames and no overlap in the result."""
    done = 0
    while done < total:
        overlap = 5 if done else 0
        length = min(81,total-done+overlap)
        yield done,length,overlap
        done += length-overlap


def motion(name, params, action, reference):
    node = graph.node
    # Keep the original video available for limb geometry and contact timing.
    g = graph.mask_preview_graph(**params,mask={'expand':8,'temporal_expand':0},
                                 filename=name+'/preview.mp4')
    del g['3'],g['4']
    # Describe coat color literally so the clothing word is absent from the model input.
    action = re.sub(r'(?i)\b(?:black(?: and white)? )?tuxedo (cat|kitten)\b',
                    r'black and white \1',action)
    description = ('One small, lifelike upright pet. Its short neck and narrow sloping shoulders flow '
                   'into a compact furry body. Continuous natural fur extends from the chest down both '
                   'tapered forelegs to small rounded paws, each barely wider than its wrist. '
                   'The animal wears nothing. Its ears, muzzle, whiskers, chest patch and toe markings '
                   'match the reference photograph. Its eyes, eyelids and mouth follow the speaker. Its paws grip objects naturally. '
                   'The animal shares the scene lighting, shadows, focus and camera texture. '
                   'Other people remain human. '+action)
    g.update({
        '22':node('PawMotionGuide',source=['1',0],mask=['2',1],regions=['2',2]),
        '5':node('LoadImage',image=name+'/'+reference),
        '6':node('CheckpointLoaderSimple',ckpt_name='sam3.1_multiplex_fp16.safetensors'),
        '7':node('CLIPTextEncode',clip=['6',1],text='animal'),
        '8':node('SAM3_VideoTrack',images=['5',0],model=['6',0],conditioning=['7',0],
                 detection_threshold=.32,max_objects=1,detect_interval=1),
        '20':node('LoadImage',image=name+'/photo0.png'),
        '21':node('SAM3_VideoTrack',images=['20',0],model=['6',0],conditioning=['7',0],
                  detection_threshold=.32,max_objects=1,detect_interval=1),
        '23':node('LoadImage',image=name+'/plate.png'),
        '9':node('PawMotionMasks',plate=['23',0],subject=['2',1],reference=['8',0],upright=['5',0],
                 photo=['20',0],detail=['21',0]),
        '10':node('UNETLoader',unet_name='wan2.1_14B_SCAIL_2_fp8_scaled.safetensors',weight_dtype='default'),
        '11':node('LoraLoaderModelOnly',model=['10',0],lora_name='wan2.1_SCAIL_2_DPO_lora_bf16.safetensors',strength_model=1.),
        '15a':node('LoraLoaderModelOnly',model=['11',0],lora_name='wan2.1_SCAIL_2_relight_lora_bf16.safetensors',strength_model=1.),
        '12':node('LoraLoaderModelOnly',model=['15a',0],lora_name='lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank128_bf16.safetensors',strength_model=.8),
        '13':node('ModelSamplingSD3',model=['12',0],shift=5.),
        '14':node('VAELoader',vae_name='Wan2_1_VAE_bf16.safetensors'),
        '15':node('CLIPLoader',clip_name='umt5_xxl_fp8_e4m3fn_scaled.safetensors',type='wan',device='default'),
        '16':node('CLIPTextEncode',clip=['15',0],text=description),
        '17':node('CLIPTextEncode',clip=['15',0],text=''),
        '18':node('CLIPVisionLoader',clip_name='clip_vision_h.safetensors'),
        '19':node('CLIPVisionEncode',clip_vision=['18',0],image=['9',3],crop='none'),
    })
    previous = joined = None
    for done,length,overlap in windows(params['length']):
        key = str(100+done)
        extra = {'previous_frames':previous} if previous else {}
        g[key] = node('WanSCAILToVideo',positive=['16',0],negative=['17',0],vae=['14',0],
            width=params['width'],height=params['height'],length=length,batch_size=1,
            pose_video=['22',0],pose_video_mask=['9',0],reference_image=['9',2],reference_image_mask=['9',1],
            clip_vision_output=['19',0],pose_strength=1.,pose_start=0.,pose_end=1.,replacement_mode=True,
            video_frame_offset=done,previous_frame_count=5,**extra)
        g[key+'1'] = node('KSampler',model=['13',0],positive=[key,0],negative=[key,1],latent_image=[key,2],
                          seed=703+done,steps=6,cfg=1.,sampler_name='euler',scheduler='simple',denoise=1.)
        g[key+'2'] = node('VAEDecode',samples=[key+'1',0],vae=['14',0])
        previous = [key+'2',0]
        if joined:
            g[key+'3'] = node('ImageFromBatch',image=previous,batch_index=overlap,length=length-overlap)
            g[key+'4'] = node('ImageBatch',image1=joined,image2=[key+'3',0])
            joined = [key+'4',0]
        else:
            joined = previous
    # Keep the untouched prediction to distinguish missing movement from clipping.
    g['30'] = node('HengeSaveVideo',images=joined,filename=name+'/raw.mp4',trim_frames=params['trim_frames'],fps=24.)
    # Detect actual animal contours after rendering. The source track stays
    # unchanged for SCAIL-2 conditioning and as the conservative fallback.
    g['33'] = node('SAM3_VideoTrack',images=joined,model=['6',0],conditioning=['7',0],
                   detection_threshold=.32,max_objects=4,detect_interval=2)
    g['34'] = node('PawSilhouette',mask=['2',1],regions=['2',2],animals=['33',0])
    g['31'] = node('PawFinish',source=['1',0],generated=joined,mask=['34',0])
    g['32'] = node('HengeSaveVideo',images=['31',0],filename=name+'/shot_result.mp4',trim_frames=params['trim_frames'],fps=24.)
    return g


def examples():
    params = shot('test',[720,536,107],[.5,.4],'Draft')
    return [background('test'),still('test',4),tracking(params,'test/preview.mp4'),
            motion('test',params,'','opening.png')]


def generate(folder,quality,progress,method,action='',use_opening=False):
    if not use_opening:
        prepare_opening(folder,progress,method)
    progress('Transferring movement',45)
    params = settings(folder,quality)
    dest = COMFY/'input'/folder.name
    reference = 'render-'+secrets.token_hex(8)+'.png'
    shutil.copyfile(dest/'opening.png',dest/reference)
    try:
        execute(motion(folder.name,params,action,reference))
    finally:
        (dest/reference).unlink(missing_ok=True)
    progress('Restoring sound',95)
    output = COMFY/'output'/folder.name
    rendered = output/'shot_result.mp4'
    if any(probe(p)[2]!=params['trim_frames'] for p in (rendered,output/'raw.mp4')):
        raise ValueError('Incomplete video. Check pod logs.')
    shutil.copyfile(output/'raw.mp4',folder/'unblended.mp4')
    ff('-i',rendered,'-protocol_whitelist','file','-f','mov','-i',folder/'source',
       '-map','0:v:0','-map','1:a:0?','-c:v','copy','-c:a','aac','-t',str(params['trim_frames']/24),
       '-movflags','+faststart',folder/'pet.mp4')
