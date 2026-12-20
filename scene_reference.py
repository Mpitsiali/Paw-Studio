"""Optional opening-frame edit using the cached image editor and tracked mask."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from foreground import edit_region


def opening_edit(frame, person, protected, sitting, photos, editor):
    """Mark just the selected person. Restore surrounding pixels and foreground props."""
    region = edit_region(person, protected)
    if not person.any() or not region.any():
        raise ValueError('The person is hidden at the start. Use the normal video mode.')
    guide = np.array(frame)
    guide[person & region] = guide[person & region] * .38 + np.array([43, 230, 160]) * .62
    size = tuple(max(64, round(x/16)*16) for x in frame.size)
    position = ('Seated naturally on its haunches, with a compact torso and visible front paws.'
                if sitting else 'Standing upright with natural animal proportions and front paws.')
    edited = editor(
        image=[Image.fromarray(guide).resize(size)] + photos,
        prompt=('In image 1 replace only the person tinted green with the exact pet shown in '
                'the following photos. Remove all green tint and all human clothing and hands '
                'from the selected figure. ' + position +
                ' Match the original posture, camera angle and lighting. Keep the markings '
                'around the mouth, eyes, chest and paws. Preserve objects in front, all other '
                'people, and the original background. Photorealistic.'),
        width=size[0], height=size[1], guidance_scale=1., num_inference_steps=4
    ).images[0].convert('RGB').resize(frame.size, Image.Resampling.LANCZOS)
    # Feather inward so even a changed background cannot spill into a protected pixel.
    distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    alpha = Image.fromarray((np.minimum(distance / 4, 1)*255).astype(np.uint8))
    return Image.composite(edited, frame, alpha)


def condition_opening(scene, person, inputs, size):
    """Wan takes a character reference separately from the background frame."""
    box = Image.fromarray(person.astype(np.uint8)).getbbox()
    if not box:
        raise ValueError('Choose a visible person on the opening frame.')
    x, y, right, bottom = box
    crop = scene.crop((max(x-19,0), max(y-19,0),
                       min(right+19,scene.width), min(bottom+19,scene.height)))
    opening = scene.resize(size, Image.Resampling.LANCZOS)
    # The black mask keeps this frame intact. Later masks still follow the source.
    inputs['background_video'][0] = opening
    inputs['mask_video'][0] = Image.new('RGB', size, 'black')
    return ImageOps.pad(crop, size, color='#888888'), opening
