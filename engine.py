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
from tracking import Tracker, video_masks
from pose import WholeBody

FPS = 12
LIMIT = 60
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
                    'fps=12,scale=960:960:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1',
                    '-frames:v', str(LIMIT+1), folder/'%03d.png'], check=True, timeout=90)
    frames = sorted(folder.glob('*.png'))
    if len(frames) > LIMIT:
        raise ValueError('Choose a clip up to 5 seconds long.')
    if len(frames) < 6:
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
    tracker = Tracker(frames[0], mask)
    masks = []
    progress('Following movement', 5)
    for i, candidate in enumerate(video_masks(frames, mask, ROOT/'tracker')):
        if i:
            mask = tracker.advance(frames[i], candidate, i/FPS)
        masks.append(mask)
        progress('Following movement', 5+int(55*(i+1)/len(frames)))
    if len(masks) != len(frames):
        raise RuntimeError('Incomplete tracking result')
    release()
    pose = WholeBody(ROOT/'pose/process_checkpoint/pose2d/vitpose_h_wholebody.onnx/end2end.onnx')
    joints = []
    for i, (frame, mask) in enumerate(zip(frames, masks, strict=True)):
        tracker.mask = mask
        joints.append(tracker.pose(pose(frame, mask), i/FPS))
        preview = frame.copy()
        preview[mask] = frame[mask]*.5 + np.array([65,245,180])*.5
        Image.fromarray(preview).save(folder/f'highlight{i:03}.jpg', quality=92)
        progress('Checking movement', 60+int(35*(i+1)/len(frames)))
    np.savez(folder/'selection.npz', masks=masks, joints=joints)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-framerate',str(FPS),
                    '-i', folder/'highlight%03d.jpg','-pix_fmt','yuv420p','-c:v','libx264',
                    '-movflags','+faststart',folder/'preview.mp4'], check=True, timeout=60)


def skeleton(frame, mask, joints):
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
        masks, joints = data['masks'], data['joints']
    inputs = {k: [] for k in ('pose_video','face_video','mask_video','background_video')}
    originals = []
    paths = sorted(folder.glob('*.png'))
    for i, (path, mask, points) in enumerate(zip(paths, masks, joints, strict=True)):
        frame = np.array(Image.open(path).convert('RGB'))
        pose, face = skeleton(frame, mask, points)
        region = cv2.dilate(mask.astype('uint8'), np.ones((65,65), np.uint8))
        background = frame.copy()
        background[region > 0] = 127
        originals.append(Image.fromarray(frame).resize(size))
        inputs['pose_video'].append(pose.resize(size))
        inputs['face_video'].append(face)
        inputs['mask_video'].append(Image.fromarray(region*255).resize(size).convert('RGB'))
        inputs['background_video'].append(Image.fromarray(background).resize(size))
        progress('Following movement', 3+int(17*(i+1)/len(paths)))
    return inputs, originals


def upright(folder, size):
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
    ref = editor(image=photos, prompt=(
        'Create one photorealistic full body studio portrait of this same pet standing upright '
        'on two hind legs like a human, front facing, forepaws relaxed at its sides, both feet '
        'visible. Preserve its exact face, fur markings, ears and colors. Neutral gray background.'),
        width=640, height=896, guidance_scale=1., num_inference_steps=4).images[0]
    return ImageOps.pad(ref, size, color='#888888')


def animate(ref, inputs, size, steps, progress):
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
                prompt='A lifelike upright pet moving naturally, detailed fur, realistic lighting.',
                segment_frame_length=segment, motion_encode_batch_size=4,
                guidance_scale=1., num_inference_steps=steps, callback_on_step_end=update,
                output_type='pil').frames[0][:count]


def release():
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def generate(folder, quality, progress):
    edge, steps = OPTIONS[quality]
    with Image.open(folder/'001.png') as im:
        size = tuple(max(64, round(edge*x/max(im.size)/16)*16) for x in im.size)
    inputs, originals = controls(folder, size, progress)
    release()
    progress('Preparing your pet', 22)
    ref = upright(folder, size)
    release()
    progress('Preparing motion', 35)
    frames = animate(ref, inputs, size, steps, progress)
    release()
    progress('Saving video', 97)
    for i, (new, old, mask) in enumerate(zip(frames, originals, inputs['mask_video'], strict=True)):
        alpha = cv2.GaussianBlur(np.array(mask.convert('L')), (11,11), 3)
        Image.composite(new, old, Image.fromarray(alpha)).save(folder/f'out{i:03}.jpg', quality=96)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-framerate',str(FPS),'-i',
                    folder/'out%03d.jpg','-f','mov','-i',folder/'source','-map','0:v','-map','1:a:0?',
                    '-t',str(len(frames)/FPS),'-c:v','libx264','-pix_fmt','yuv420p','-crf','17',
                    '-c:a','aac','-movflags','+faststart',folder/'pet.mp4'], check=True, timeout=90)
