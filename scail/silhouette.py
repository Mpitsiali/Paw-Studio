"""Extend the final composite with the generated pet, never the driving mask."""
import cv2
import numpy as np


def extend(base, candidates, protected, previous=None):
    """Match one pet to the selected performer. Return the original on uncertainty."""
    person = base > .5
    size = int(person.sum())
    h,w = person.shape
    if size < max(32,h*w*.002) or not len(candidates):
        return base, None
    ranked = []
    for index, small in enumerate(candidates):
        pet = cv2.resize(small.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
        area = int(pet.sum())
        overlap = int((pet & person).sum())
        if overlap < .28*size or overlap < .58*area:
            continue
        score = 2*overlap/(area+size)
        if index == previous:
            score += .05
        ranked.append((score,index,pet))
    ranked.sort(key=lambda item:item[0], reverse=True)
    if not ranked or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.10):
        return base, None
    _,winner,pet = ranked[0]
    # Keep only components anchored to the person. A second animal in the
    # background must not enter the composite even if SAM merges track IDs.
    count,labels,stats,_ = cv2.connectedComponentsWithStats(pet.astype(np.uint8))
    covered = np.bincount(labels[person],minlength=count)
    keep = (covered >= .50*stats[:,cv2.CC_STAT_AREA]) & (covered >= 12)
    keep[0] = False
    extra = keep[labels] & ~person & ~protected
    if not extra.any():
        return base,winner
    # A distant extension is more likely a merged background object. Reject
    # that connected addition as a whole instead of cutting through its tip.
    distance = cv2.distanceTransform((~person).astype(np.uint8),cv2.DIST_L2,5)
    limit = min(.14*min(h,w),.27*np.sqrt(size))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(extra.astype(np.uint8))
    far = np.bincount(labels[distance>limit],minlength=count)
    touch = np.bincount(labels[distance<=1.5],minlength=count)
    good = (far==0) & (touch>=2) & (stats[:,cv2.CC_STAT_AREA] <= .28*size)
    good[0] = False
    out = base.copy()
    out[good[labels]] = 1.
    return out,winner


class PawSilhouette:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'mask':('MASK',),'regions':('HENGE_REGIONS',),
                            'animals':('SAM3_TRACK_DATA',)}}

    RETURN_TYPES = ('MASK',)
    FUNCTION = 'apply'
    CATEGORY = 'Paw'

    def apply(self,mask,regions,animals):
        from comfy.ldm.sam3.tracker import unpack_masks
        import torch
        packed = animals.get('packed_masks')
        props = regions.get('paw_protected')
        if (props is None or props.shape!=mask.shape or packed is None
                or packed.shape[0]!=len(mask) or not packed.shape[1]):
            return (mask,)
        result = mask.detach().cpu().clone()
        previous = None
        for i in range(len(mask)):
            # Decode one frame at a time to keep full-resolution tracks off GPU.
            candidates = unpack_masks(packed[i:i+1])[0].detach().cpu().numpy()
            base = result[i].float().numpy()
            protected = props[i].detach().cpu().bool().numpy()
            updated,previous = extend(base,candidates,protected,previous)
            result[i] = torch.from_numpy(updated)
        return (result,)
