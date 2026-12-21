"""Match a generated RGB foreground to camera footage in [0,1] display space."""
import cv2
import numpy as np


def estimate(source, generated, mask):
    """Sample unchanged surroundings, rejecting motion and mismatched patches."""
    binary = (mask > .5).astype(np.uint8)
    if not binary.any():
        return None
    h,w = binary.shape
    radius = max(10,round(min(h,w)*.14))
    ring = cv2.dilate(binary,np.ones((radius,radius),np.uint8))
    ring -= cv2.dilate(binary,np.ones((9,9),np.uint8))
    a,b = source[::3,::3],generated[::3,::3]
    clean = (ring[::3,::3]>0) & (np.max(np.abs(a-b),axis=2)<.16)
    if clean.sum()<64:
        return None
    a,b = a[clean],b[clean]
    diff = a-b
    mid = np.median(diff,axis=0)
    # A separate shadow correction prevents a bright surround tinting black fur.
    low = b.mean(axis=1)<.25
    shadow = np.median(diff[low],axis=0) if low.sum()>=32 else mid
    return np.clip(np.stack([shadow,mid]),-.055,.055).astype(np.float32)


def camera_match(source, generated, mask):
    """Compare normalized high-frequency detail in the same subject region."""
    region = cv2.erode((mask>.5).astype(np.uint8),np.ones((7,7),np.uint8))>0
    if region.sum()<512:
        return None

    def score(frame):
        gray = cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        gradient = cv2.magnitude(cv2.Sobel(gray,-1,1,0),cv2.Sobel(gray,-1,0,1))
        edges = region & (gradient>.055)
        if edges.sum()<100:
            return None
        return float(np.abs(cv2.Laplacian(gray,-1)[edges]).sum()/gradient[edges].sum())

    original, rendered = score(source), score(generated)
    if original is None or rendered is None:
        return None
    # Match only excessive sharpness. Avoid flattening naturally detailed fur.
    return float(np.clip((rendered/max(original,.06)-1.3)*.52,0,.68))


def camera_cast(source, generated, mask):
    """Bound black-level and neutral highlight shifts using the local camera range."""
    area = mask>.5
    if area.sum()<512:
        return None
    y,x = np.where(area)
    pad = max(8,int(min(area.shape)*.12))
    crop = source[max(0,y.min()-pad):y.max()+pad:3,max(0,x.min()-pad):x.max()+pad:3]
    samples = crop.reshape(-1,3)
    samples = samples[np.ptp(samples,axis=1)<.16]
    if len(samples)<128:
        return None
    lum = samples.mean(1)
    lo,hi = np.percentile(lum,[5,95])
    if hi-lo<.25:
        return None
    shadow = np.median(samples[lum<=lo],axis=0)
    light = np.median(samples[lum>=hi],axis=0)
    floor = np.percentile(generated[area].mean(1)[::5],3)
    black = np.clip(shadow-shadow.mean(),-.02,.02)+np.clip(shadow.mean()-floor,-.018,.035)
    white = np.clip(light-light.mean(),-.035,.035)
    return np.stack((black,white)).astype(np.float32)


def composite(source, generated, mask, tone, match=0.):
    binary = (mask>.5).astype(np.uint8)
    if not binary.any():
        return source.copy()
    # Restrict the transition to the first two pixels, independent of resolution.
    dist = cv2.distanceTransform(binary,cv2.DIST_L2,5)
    alpha = np.minimum(mask.clip(0.,1.),np.clip((dist-.25)/1.5,0,1))
    # Apply the camera correction only inside the silhouette. Neither the
    # narrow alpha boundary nor the source background gets a blur filter.
    lum = cv2.cvtColor(generated,cv2.COLOR_RGB2GRAY)
    if match>0:
        amount = match*np.clip((dist-1.5)/2.,0,1)
        low = cv2.GaussianBlur(generated,(5,5),.85)
        generated = generated+amount[...,None]*(low-generated)
    mix = np.clip((lum-.1)/.4,0.,1.)[...,None]
    correction = tone[0]+mix*(tone[1]-tone[0])
    adjusted = np.clip(generated+correction,0.,1.)
    return np.where(binary[...,None],source+alpha[...,None]*(adjusted-source),source)


class PawFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'source':('IMAGE',),'generated':('IMAGE',),'mask':('MASK',)}}

    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'apply'
    CATEGORY = 'Paw'

    def apply(self,source,generated,mask):
        import torch
        if source.shape!=generated.shape or source.shape[:3]!=mask.shape:
            raise ValueError('Mismatched motion and mask dimensions.')
        result = torch.empty_like(source,device='cpu')
        def frames(i):
            return [x[i].detach().cpu().float().numpy() for x in (source,generated,mask)]
        estimates, focus, casts = [], [], []
        for i in range(len(source)):
            inputs = frames(i)
            estimates.append(estimate(*inputs))
            focus.append(camera_match(*inputs))
            casts.append(camera_cast(*inputs))
        for i in range(len(source)):
            # Use neighboring frames to prevent exposure flicker at a moving edge.
            nearby = [v for v in estimates[max(0,i-4):i+5] if v is not None]
            tone = .8*np.median(nearby,axis=0) if nearby else np.zeros((2,3),np.float32)
            local = [v for v in casts[max(0,i-5):i+6] if v is not None]
            if local and casts[i] is not None:
                tone = np.clip(tone+.65*np.median(local,axis=0),-.06,.06)
            strengths = [v for v in focus[max(0,i-3):i+4] if v is not None]
            match = float(np.median(strengths)) if strengths and focus[i] is not None else 0.
            result[i] = torch.from_numpy(composite(*frames(i),tone,match))
        return (result,)


def motion_guide(frame, selected, protect_head=True):
    """Suppress lapels and fabric patterns while retaining moving contours."""
    inside = (selected>.5).astype(np.uint8)
    if not inside.any():
        return frame.copy()
    scale = min(inside.shape)/512
    radius = max(4.,12*scale)
    distance = cv2.distanceTransform(inside,cv2.DIST_L2,5)
    # Thin extremities and boundaries remain unchanged. Preserve all geometry.
    weight = np.clip((distance-5*scale)/radius,0.,1.)[...,None]
    if protect_head:
        # Keep the upper central head region intact. The soft margin avoids
        # introducing a hard line across the neck. No face detector required.
        y,x = np.where(inside)
        height = y.max()-y.min()+1
        top = x[y<y.min()+.14*height]
        cx = np.median(top)
        width = np.clip(np.percentile(top,95)-np.percentile(top,5),.17*height,.43*height)
        yy,xx = np.ogrid[:inside.shape[0],:inside.shape[1]]
        edge = np.maximum(np.abs(xx-cx)/(.69*width),(yy-y.min())/(1.35*width))
        weight *= np.clip((edge-.92)*5,0,1)[...,None]
    coarse = cv2.GaussianBlur(frame, (0,0),radius)
    # Reduce broad shirt/jacket contrast as well as local texture.
    simplified = .43*coarse+.57*np.float32(.38)
    return frame + weight*.88*(simplified-frame)


class PawMotionGuide:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'source':('IMAGE',),'mask':('MASK',),'regions':('HENGE_REGIONS',)}}

    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'apply'
    CATEGORY = 'Paw'

    def apply(self,source,mask,regions):
        import torch
        # The unexpanded person track keeps detail reduction off the background.
        person = regions.get(1)
        if person is None or person.shape!=mask.shape:
            return (source,)
        selected = (person.cpu()>.5) & (mask.cpu()>.5)
        result = torch.empty_like(source,device='cpu')
        for i in range(len(source)):
            frame = source[i].detach().cpu().float().numpy()
            result[i] = torch.from_numpy(motion_guide(frame,selected[i].numpy(),protect_head=False))
        return (result,)
