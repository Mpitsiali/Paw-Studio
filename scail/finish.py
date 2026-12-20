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


def composite(source, generated, mask, tone):
    binary = (mask>.5).astype(np.uint8)
    if not binary.any():
        return source.copy()
    # Restrict the transition to the first two pixels, independent of resolution.
    dist = cv2.distanceTransform(binary,cv2.DIST_L2,5)
    alpha = np.minimum(mask.clip(0.,1.),np.clip((dist-.25)/1.5,0,1))
    # Keep hairy contours crisp. Correct luminance only, bounded by local extrema.
    lum = cv2.cvtColor(generated,cv2.COLOR_RGB2GRAY)
    soft = cv2.GaussianBlur(lum,(5,5),.85)
    detail = np.clip((lum-soft)*.28,-.014,.014)
    kernel = np.ones((3,3),np.uint8)
    detail = np.clip(lum+detail,cv2.erode(lum,kernel),cv2.dilate(lum,kernel))-lum
    mix = np.clip((lum-.1)/.4,0.,1.)[...,None]
    correction = tone[0]+mix*(tone[1]-tone[0])
    adjusted = np.clip(generated+correction+detail[...,None],0.,1.)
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
        estimates = [estimate(*frames(i)) for i in range(len(source))]
        for i in range(len(source)):
            # Use neighboring frames to prevent exposure flicker at a moving edge.
            nearby = [v for v in estimates[max(0,i-4):i+5] if v is not None]
            tone = .8*np.median(nearby,axis=0) if nearby else np.zeros((2,3),np.float32)
            result[i] = torch.from_numpy(composite(*frames(i),tone))
        return (result,)
