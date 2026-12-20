"""Preserve foreground objects in both the conditioning video and final composite."""
import cv2
import numpy as np


def indicator_pair(frame, previous=None):
    """Locate two nearby red mic LEDs. A persistent pair is required by the caller."""
    h, w = frame.shape[:2]
    lights = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV), (155,120,125), (179,255,255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(lights)
    candidates = [(x,y) for (x,y), area in zip(centers[1:], stats[1:,4])
                  if .000015*w*h <= area <= .00035*w*h and .15*w<x<.85*w and .25*h<y<.85*h]
    pairs = [np.float32([a,b]) for a in candidates[:30] for b in candidates[:30]
             if .04*w < b[0]-a[0] < .19*w and abs(a[1]-b[1]) < .3*(b[0]-a[0])]
    if not pairs:
        return None
    if previous is None:
        return pairs[0] if len(pairs) == 1 else None
    nearest = min(pairs, key=lambda p: np.linalg.norm(p-previous))
    return nearest if np.linalg.norm(nearest-previous) < w*.08 else None


def microphones(frames):
    # Recover thin stems which segmentation often misses on a dark suit.
    pairs = []
    last = None
    for frame in frames:
        pair = indicator_pair(frame, last)
        if pair is not None:
            last = pair
        pairs.append(pair)
    if sum(p is not None for p in pairs) < .7*len(frames):
        return [None]*len(frames)
    for i in range(1,len(pairs)-1):
        if pairs[i] is None and pairs[i-1] is not None and pairs[i+1] is not None:
            pairs[i] = (pairs[i-1]+pairs[i+1])/2
    return pairs


def mic_mask(shape, pair):
    layer = np.zeros(shape, np.uint8)
    if pair is not None:
        span = pair[1,0]-pair[0,0]
        for (x,y), side in zip(pair, (-1,1)):
            def point(d):
                return (round(x+side*d*.56*span),round(y+d*span))
            cv2.line(layer, point(0), point(2.04), 1, max(2,round(span*.065)))
            cv2.line(layer, point(-.23), point(.05), 1, max(3,round(span*.17)))
    return layer.astype(bool)


class Objects:
    def __init__(self, root, device='cuda'):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        self.device = device
        path = str(root/'objects')
        self.reader = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            path, local_files_only=True).eval().to(device)
        path = str(root/'tracker')
        self.processor = Sam2VideoProcessor.from_pretrained(path, local_files_only=True)
        self.segmenter = Sam2VideoModel.from_pretrained(path, local_files_only=True).eval().to(device)

    def boxes(self, frame):
        inputs = self.reader(images=frame, text='sheet of paper. flag. banner. lectern. microphone.',
                             return_tensors='pt').to(self.device)
        result = self.reader.post_process_grounded_object_detection(
            self.detector(**inputs), inputs.input_ids, threshold=.28, text_threshold=.22,
            target_sizes=[frame.shape[:2]])[0]
        boxes = []
        for label, box, score in zip(result['text_labels'],result['boxes'].cpu().numpy(),
                                     result['scores'].tolist()):
            if not any(k in label for k in ('paper','flag','banner','lectern','microphone')):
                continue
            boxes.append((score, label, box.tolist()))
        return sorted(boxes, reverse=True)[:6]

    def segment(self, frame, boxes):
        session = self.processor.init_video_session(video=[frame], inference_device=self.device)
        self.processor.add_inputs_to_inference_session(inference_session=session, frame_idx=0,
            obj_ids=list(range(1,len(boxes)+1)), input_boxes=[[b for _,_,b in boxes]])
        output = self.segmenter(inference_session=session, frame_idx=0)
        return self.processor.post_process_masks([output.pred_masks],
            original_sizes=[list(frame.shape[:2])], binarize=False)[0].reshape(
            len(boxes), *frame.shape[:2]).gt(0).cpu().numpy()

    def protect(self, frame, pair):
        protected = mic_mask(frame.shape[:2], pair)
        boxes = self.boxes(frame)
        if boxes:
            for (_,label,_), mask in zip(boxes,self.segment(frame,boxes),strict=True):
                # Prevent a tiny prompt growing into a full-person mask.
                limit = .95 if 'flag' in label or 'banner' in label else .4 if 'lectern' in label else .18
                if .0001 < mask.mean() < limit:
                    protected |= mask
        return protected


def edit_region(mask, protected):
    # Leave space for fur, ears and paws. Keep object pixels in front.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(39,39))
    return cv2.dilate(mask.astype(np.uint8),kernel).astype(bool) & ~protected


def seated_scene(joints, pairs):
    visible = joints[np.count_nonzero(joints[:,:17,2] > .2, axis=1) >= 4]
    return (any(p is not None for p in pairs) or
            bool(len(visible) and (visible[:,13:17,2] > .3).mean() < .25))
