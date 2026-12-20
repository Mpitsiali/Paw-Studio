"""One clip at a time. No implicit downloads in inference."""
import gc
import math
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.models import detection as det
from diffusers import Flux2KleinPipeline, WanAnimatePipeline, AutoencoderKLWan

from models import ROOT
from tracking import Tracker, video_masks, visible_masks
from foreground import Objects, microphones, edit_region, seated_scene
from pose import WholeBody
from scene_reference import opening_edit, condition_opening

FPS = 25
LIMIT = 10 * FPS
OPTIONS = {'Draft': (384, 10), 'Standard': (512, 20), 'High': (640, 30)}


def detectors():
    return det.maskrcnn_resnet50_fpn(weights='DEFAULT').eval()


def preflight():
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 44*2**30:
        raise ValueError('Select one 48 GB A40. Stop this pod now.')
    with open('/proc/meminfo') as mem:
        ram = int(mem.readline().split()[1]) * 1024
    try:
        with open('/sys/fs/cgroup/memory.max') as limit:
            ram = min(ram, int(limit.read()))
    except (OSError, ValueError):
        pass
    if ram < 60 * 2**30:
        raise ValueError('Select a pod with at least 64 GB system RAM. Stop this pod now.')
    if not torch.cuda.is_bf16_supported():
        raise ValueError('This GPU is incompatible. Stop this pod now.')


def decode(folder):
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist', 'file',
                    '-f', 'mov', '-i', folder/'source', '-an', '-vf',
                    'fps=25:round=up,scale=960:960:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1',
                    '-frames:v', str(LIMIT+1), folder/'%03d.png'], check=True, timeout=90)
    frames = sorted(folder.glob('*.png'))
    if len(frames) > LIMIT:
        raise ValueError('Choose a clip up to 10 seconds long.')
    if len(frames) < FPS//2:
        raise ValueError('Choose a clip at least half a second long.')
    return frames


def detect(model, frame, threshold=.65):
    tensor = torch.from_numpy(frame).permute(2, 0, 1).cuda().float()/255
    pred = model([tensor])[0]
    take = ((pred['labels'] == 1) & (pred['scores'] > threshold)).nonzero().flatten()[:12]
    return {k: v[take].cpu().numpy() for k, v in pred.items()}


def select(pred, point):
    x, y = point
    for mask in pred['masks'][:, 0] > .5:
        if mask[min(int(y*mask.shape[0]), mask.shape[0]-1),
                min(int(x*mask.shape[1]), mask.shape[1]-1)]:
            return mask
    raise ValueError('Click inside a visible person on the first frame.')


@torch.inference_mode()
def preview(folder, point, progress):
    frames = [np.array(Image.open(path).convert('RGB')) for path in sorted(folder.glob('*.png'))]
    progress('Selecting person', 2)
    mask = select(detect(detectors().cuda(), frames[0]), point)
    candidates = []
    progress('Following movement', 5)
    for i, candidate in enumerate(video_masks(frames, mask, ROOT/'tracker')):
        candidates.append(candidate)
        progress('Following movement', 5+int(35*(i+1)/len(frames)))
    if len(candidates) != len(frames):
        raise RuntimeError('Incomplete tracking result')
    pairs = microphones(frames)
    masks = list(visible_masks(frames, candidates, FPS))
    del candidates
    release()
    objects = Objects(ROOT)
    protected = []
    for i, frame in enumerate(frames):
        front = objects.protect(frame, pairs[i])
        protected.append(front)
        masks[i] = masks[i] & ~front
        progress('Preserving foreground objects', 40+int(35*(i+1)/len(frames)))
    del objects
    release()
    pose = WholeBody(ROOT/'pose/process_checkpoint/pose2d/vitpose_h_wholebody.onnx/end2end.onnx')
    joints = []
    tracker = None
    for i, (frame, current) in enumerate(zip(frames, masks, strict=True)):
        # A foreground banner may leave only hands at either edge.
        # Avoid treating those fragments as a new face or body.
        occluded = protected[i].mean() > .25 and current.sum() < .32*mask.sum()
        if occluded or current.sum() < max(100, .08*mask.sum()):
            current[:] = False
            tracker = None
            joints.append(np.zeros((133,3), np.float32))
        else:
            if tracker is None:
                tracker = Tracker(frame, current)
            tracker.mask = current
            joints.append(tracker.pose(pose(frame, current), i/FPS))
        preview = frame.copy()
        preview[current] = frame[current]*.5 + np.array([65,245,180])*.5
        Image.fromarray(preview).save(folder/f'highlight{i:03}.jpg', quality=92)
        progress('Checking movement', 75+int(22*(i+1)/len(frames)))
    if sum(m.any() for m in masks) < .45*len(masks):
        raise ValueError('The person was hidden for most of this clip. Try selecting again.')
    np.savez(folder/'selection.npz', masks=masks, joints=joints, protected=protected,
             seated=seated_scene(np.asarray(joints), pairs))
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-framerate',str(FPS),
                    '-i', folder/'highlight%03d.jpg','-pix_fmt','yuv420p','-c:v','libx264',
                    '-movflags','+faststart',folder/'preview.mp4'], check=True, timeout=60)


def skeleton(frame, mask, joints):
    if not mask.any():
        return Image.new('RGB',(frame.shape[1],frame.shape[0])), Image.new('RGB',(512,512))
    ys, _ = np.where(mask)
    points = joints[:17,:2].astype(int).tolist()
    points.append(((np.array(points[5])+points[6])//2).tolist())
    confidence = list(joints[:17,2]) + [min(joints[5,2], joints[6,2])]
    edges = [(17,6),(17,5),(6,8),(8,10),(5,7),(7,9),(17,12),(12,14),
             (14,16),(17,11),(11,13),(13,15),(17,0),(0,2),(2,4),(0,1),(1,3)]
    pose = np.zeros_like(frame)
    for i, (a, b) in enumerate(edges):
        if min(confidence[a], confidence[b]) < .2:
            continue
        color = cv2.cvtColor(np.uint8([[[i*10,255,255]]]), cv2.COLOR_HSV2RGB)[0,0].tolist()
        cv2.line(pose, points[a], points[b], color, 7, cv2.LINE_AA)
        cv2.circle(pose, points[b], 5, color, -1)
    for hand in (joints[91:112], joints[112:133]):
        for finger in range(5):
            prev = 0
            for joint in range(1+finger*4,5+finger*4):
                if min(hand[prev,2],hand[joint,2]) > .3:
                    color = cv2.cvtColor(np.uint8([[[(joint-1)*9,255,255]]]), cv2.COLOR_HSV2RGB)[0,0].tolist()
                    cv2.line(pose, hand[prev,:2].astype(int).tolist(), hand[joint,:2].astype(int).tolist(),
                             color, 2, cv2.LINE_AA)
                prev = joint
    x, y = points[0]
    radius = max(18, int((ys.max()-ys.min())*.14))
    face = Image.fromarray(frame).crop((x-radius,y-radius,x+radius,y+radius)).resize((512,512))
    return Image.fromarray(pose), face


def controls(folder, size, progress):
    with np.load(folder/'selection.npz') as data:
        masks, joints, protected = data['masks'], data['joints'], data['protected']
    inputs = {k: [] for k in ('pose_video','face_video','mask_video','background_video')}
    originals = []
    paths = sorted(folder.glob('*.png'))
    for i, (path, mask, points) in enumerate(zip(paths, masks, joints, strict=True)):
        frame = np.array(Image.open(path).convert('RGB'))
        pose, face = skeleton(frame, mask, points)
        region = edit_region(mask, protected[i]).astype(np.uint8)
        background = frame.copy()
        background[region > 0] = 127
        originals.append(Image.fromarray(frame).resize(size))
        inputs['pose_video'].append(pose.resize(size))
        inputs['face_video'].append(face)
        inputs['mask_video'].append(Image.fromarray(region*255).resize(size).convert('RGB'))
        inputs['background_video'].append(Image.fromarray(background).resize(size))
        progress('Following movement', 3+int(17*(i+1)/len(paths)))
    return inputs, originals


def seated(folder):
    with np.load(folder/'selection.npz') as data:
        return bool(data['seated'])


def pet_editor(folder):
    photos = []
    for path in sorted(folder.glob('photo*')):
        with Image.open(path, formats=['JPEG','PNG','WEBP']) as photo:
            if photo.width*photo.height > 32_000_000:
                raise ValueError('Use pet photos under 32 megapixels.')
            pic = ImageOps.exif_transpose(photo).convert('RGB')
            pic.thumbnail((768,768))
            photos.append(pic)
    editor = Flux2KleinPipeline.from_pretrained(str(ROOT/'pet'), torch_dtype=torch.bfloat16)
    editor.to('cuda')
    return editor, photos


@torch.inference_mode()
def prepare_opening(folder, progress):
    with np.load(folder/'selection.npz') as data:
        mask = data['masks'][0].copy()
        front = data['protected'][0].copy()
        sitting = bool(data['seated'])
    if not mask.any():
        raise ValueError('The person is hidden at the start. Use the normal video mode.')
    frame = Image.open(folder/'001.png').convert('RGB')
    progress('Preparing the pet photos', 10)
    editor, photos = pet_editor(folder)
    progress('Placing your pet in the scene', 40)
    scene = opening_edit(frame, mask, front, sitting, photos, editor)
    # Keep previews out of the numbered PNG sequence.
    scene.save(folder/'opening.webp', lossless=True)


def upright(folder, size):
    editor, photos = pet_editor(folder)
    posture = ('Seated naturally on its haunches, with a compact animal torso and both front paws '
               'resting forward on a low ledge, ready to gesture. Frame its head, ears, chest and paws.'
               if seated(folder) else
               'Full body upright on its hind legs, forepaws relaxed at its sides, both feet visible.')
    ref = editor(image=photos, prompt=(
        'One photorealistic front-facing portrait of this exact pet. '+posture+
        ' Preserve the real animal proportions, whiskers, eye color, markings around the nose and '
        'mouth, bib and individual paw colors. Natural fur. Neutral gray background. No human hands.'),
        width=640, height=896, guidance_scale=1., num_inference_steps=4).images[0]
    return ImageOps.pad(ref, size, color='#888888')


def animate(ref, inputs, size, steps, progress, sitting=False):
    vae = AutoencoderKLWan.from_pretrained(str(ROOT/'motion'/'vae'), torch_dtype=torch.float32)
    vae.enable_tiling()
    pipe = WanAnimatePipeline.from_pretrained(str(ROOT/'motion'), vae=vae, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    count = len(inputs['pose_video'])
    segment = min(33, max(9, 4*math.ceil((count-1)/4)+1))
    total = steps * math.ceil((count-1)/(segment-1))
    done = 0

    def update(pipe, i, t, kwargs):
        nonlocal done
        done += 1
        progress('Creating your video', min(95, 40+int(55*done/total)))
        return kwargs

    return pipe(image=ref, **inputs, mode='replace', width=size[0], height=size[1],
                prompt=('A seated pet gesturing naturally with its front paws. ' if sitting else
                        'An upright pet moving naturally. ') +
                       'Realistic fur, consistent markings, animal paws interacting with nearby objects.',
                segment_frame_length=segment, motion_encode_batch_size=4,
                guidance_scale=1., num_inference_steps=steps, callback_on_step_end=update,
                output_type='pil').frames[0][:count]


def release():
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def generate(folder, quality, progress, use_opening=False):
    edge, steps = OPTIONS[quality]
    with Image.open(folder/'001.png') as im:
        size = tuple(max(64, round(edge*x/max(im.size)/16)*16) for x in im.size)
    inputs, originals = controls(folder, size, progress)
    release()
    progress('Preparing your pet', 22)
    if use_opening:
        with np.load(folder/'selection.npz') as data:
            first = data['masks'][0].copy()
        scene = Image.open(folder/'opening.webp').convert('RGB')
        ref, originals[0] = condition_opening(scene, first, inputs, size)
    else:
        ref = upright(folder, size)
    release()
    progress('Preparing motion', 35)
    with np.load(folder/'selection.npz') as data:
        protected = data['protected']
        visible = data['masks'].any(axis=(1,2))
    # Do not pay for denoising a fully hidden tail. Composite those frames unchanged.
    end = int(np.flatnonzero(visible)[-1])+1
    if end < 5:
        raise ValueError('Too little visible movement to animate.')
    motion = {key: values[:end] for key, values in inputs.items()}
    frames = list(animate(ref, motion, size, steps, progress, seated(folder)))
    if len(frames) != end:
        raise RuntimeError('Incomplete generated video')
    frames.extend(originals[end:])
    release()
    progress('Saving video', 97)
    for i, (new, old, mask) in enumerate(zip(frames, originals, inputs['mask_video'], strict=True)):
        alpha = cv2.GaussianBlur(np.array(mask.convert('L')), (7,7), 1.5)
        front = cv2.resize(protected[i].astype(np.uint8),size,interpolation=cv2.INTER_AREA)
        alpha[front > 0] = 0
        Image.composite(new, old, Image.fromarray(alpha)).save(folder/f'out{i:03}.jpg', quality=96)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-framerate',str(FPS),'-i',
                    folder/'out%03d.jpg','-f','mov','-i',folder/'source','-map','0:v','-map','1:a:0?',
                    '-t',str(len(frames)/FPS),'-c:v','libx264','-pix_fmt','yuv420p','-crf','17',
                    '-c:a','aac','-movflags','+faststart',folder/'pet.mp4'], check=True, timeout=90)
