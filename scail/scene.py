"""Construct an opening still on the same canvas as the driving shot."""
import cv2
import numpy as np


def place(source, mask, clean=None):
    """Mark the removal area, then guide a smaller torso with the original reach."""
    inside = cv2.resize(mask.astype(np.float32),source.shape[1::-1],
                        interpolation=cv2.INTER_NEAREST)>.5
    y,x = np.where(inside)
    if len(x)<.002*inside.size:
        raise ValueError('Choose a visible person in the first frame.')
    if clean is None:
        marked = source.copy()
        marked[inside] = 128
        return marked
    plate = source.copy()
    plate[inside] = cv2.resize(clean,source.shape[1::-1])[inside]
    # The upper part of the track estimates head position even with extended arms.
    height = y.max()-y.min()+1
    head = x[y<y.min()+.17*height]
    center = np.median(head)
    yy,xx = np.indices(inside.shape,dtype=np.float32)
    depth = (yy-y.min())/height
    # Compress the central silhouette horizontally. Retain thin, outstretched
    # arms where the animal needs to reach a prop outside its torso.
    mx = center+(xx-center)/.62
    compact = cv2.remap(inside.astype(np.uint8),mx.astype(np.float32),yy,cv2.INTER_NEAREST)>0
    dist = cv2.distanceTransform(inside.astype(np.uint8),cv2.DIST_L2,5)
    span = np.percentile(np.abs(x-center),98)
    reach = (np.abs(xx-center)>.38*span)&(depth>.22)&(dist>max(1,.024*height))
    guide = (compact|reach)&inside
    # Retain low-frequency pose cues, remove clothing, facial and hair textures.
    blurred = cv2.GaussianBlur(cv2.cvtColor(source,cv2.COLOR_BGR2GRAY),(0,0),max(2,height*.04))
    layout = plate.copy()
    layout[guide] = (70+.26*blurred[guide,None]).astype(np.uint8)
    return layout,plate,inside
