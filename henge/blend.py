"""Blend only inside the tracked mask, retaining protected object pixels."""
import cv2
import numpy as np


def blend(source, generated, mask):
    h,w = source.shape[:2]
    if generated.shape[:2] != (h,w):
        generated = cv2.resize(generated,(w,h),interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(mask.astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST)
    # Feather inwards so no rendered pixels spill onto the audience or props.
    dist = cv2.distanceTransform((m > .5).astype(np.uint8),cv2.DIST_L2,3)
    alpha = np.minimum(m,np.clip(dist/max(2.,min(h,w)*.009),0,1))[...,None]
    return (source + alpha*(generated.astype(np.float32)-source)).astype(source.dtype)


class PawComposite:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'source':('IMAGE',),'generated':('IMAGE',),'mask':('MASK',)}}

    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'apply'
    CATEGORY = 'Paw'

    def apply(self,source,generated,mask):
        import torch
        if not len(source)==len(generated)==len(mask):
            raise ValueError('Mismatched output frame counts')
        result = torch.empty_like(source,device='cpu')
        for i in range(len(source)):
            frames = [x[i].detach().cpu().float().numpy() for x in (source,generated,mask)]
            result[i] = torch.from_numpy(blend(*frames))
        return (result,)


def obscure(frame,mask):
    """Suppress source identity while keeping coarse pose and protected pixels."""
    h,w = frame.shape[:2]
    side = max(1,min(w,h)//20)
    small = cv2.resize(frame,(max(1,w//side),max(1,h//side)),interpolation=cv2.INTER_AREA)
    blurred = cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR)
    return blend(frame,blurred,mask)


class PawGuide:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'source':('IMAGE',),'mask':('MASK',)}}

    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'apply'
    CATEGORY = 'Paw'

    def apply(self,source,mask):
        import torch
        result = torch.empty_like(source,device='cpu')
        for i in range(len(source)):
            frames = [x[i].detach().cpu().float().numpy() for x in (source,mask)]
            result[i] = torch.from_numpy(obscure(*frames))
        return (result,)
