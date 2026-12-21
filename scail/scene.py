"""Frame a selected performer for a single scene edit, preserving other pixels."""
import cv2
import numpy as np


def subject_mask(frame, mask):
    """Undo the centered letterbox used by HengeLoadShot."""
    h,w = frame.shape[:2]
    mh,mw = mask.shape
    scale = min(mw/w,mh/h)
    rw,rh = min(mw,round(w*scale)),min(mh,round(h*scale))
    x,y = (mw-rw)//2,(mh-rh)//2
    crop = mask[y:y+rh,x:x+rw]
    area = cv2.resize(crop.astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST)>.5
    if area.mean()<.002:
        raise ValueError('Select a clearly visible person in the opening frame.')
    return area


def layout(frame, area):
    """Keep local pose and lighting cues. Give small, off-center subjects more pixels."""
    y,x = np.where(area)
    h,w = area.shape
    bw,bh = int(np.ptp(x))+1,int(np.ptp(y))+1
    margin = max(16,round(.32*max(bw,bh)))
    box = np.s_[max(0,y.min()-margin):min(h,y.max()+margin+1),
                max(0,x.min()-margin):min(w,x.max()+margin+1)]
    guide = frame[box].copy()
    selected = area[box]
    # Remove fine face and fabric details without changing posture or contact points.
    light = cv2.GaussianBlur(cv2.cvtColor(guide,cv2.COLOR_BGR2GRAY),(0,0),max(2,min(bw,bh)*.05))
    guide[selected] = (.45*light[selected,None]+np.array([55,133,36])).clip(0,255)
    if area.mean()>.46 or (y.min()==0 and bw>.4*w):
        framing = 'Keep the close crop and gaze. Show only the parts visible in this shot.'
    elif y.max()>=h-2 or x.min()==0 or x.max()>=w-2:
        framing = 'Keep the cropped pose. Let the body continue beyond the frame where appropriate.'
    else:
        framing = 'Keep the subject in the same position, matching the stance and support points.'
    return guide,box,framing


def restore(frame, area, box, prediction):
    """Preserve surrounding people, occluders and scenery outside the tracked area."""
    if prediction is None:
        raise ValueError('Could not read the generated preview.')
    output = frame.copy()
    h,w = frame[box].shape[:2]
    edit = cv2.resize(prediction,(w,h),interpolation=cv2.INTER_AREA)
    output[box][area[box]] = edit[area[box]]
    return output
