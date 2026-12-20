"""Follow a clicked person between detections using local feature motion."""
import cv2
import numpy as np


def bounds(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return np.array([x, y, x+w, y+h], dtype=np.float32)


def motion(old, new, mask):
    # Check each feature in both directions to discard unreliable matches.
    inside = cv2.erode(mask.astype(np.uint8), np.ones((5,5), np.uint8))
    p = cv2.goodFeaturesToTrack(old, 120, .01, 5, mask=inside)
    if p is None or len(p) < 5:
        return None
    q, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, p, None, winSize=(25,25))
    back, valid, _ = cv2.calcOpticalFlowPyrLK(new, old, q, None, winSize=(25,25))
    keep = (ok & valid).ravel().astype(bool) & (np.linalg.norm(back-p, axis=2).ravel() < 2)
    if keep.sum() < 5:
        return None
    delta = (q-p)[keep,0]
    shift = np.median(delta, axis=0)
    if np.mean(np.linalg.norm(delta-shift, axis=1) < 8) < .45:
        return None
    return shift


def video_masks(frames, selection, directory, device='cuda'):
    """Propagate only the clicked instance, without choosing a new person per frame."""
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    processor = Sam2VideoProcessor.from_pretrained(str(directory), local_files_only=True)
    model = Sam2VideoModel.from_pretrained(str(directory), local_files_only=True).eval().to(device)
    with torch.inference_mode():
        session = processor.init_video_session(video=frames, inference_device=device,
                                               dtype=torch.float32)
        processor.add_inputs_to_inference_session(inference_session=session, frame_idx=0,
                                                  obj_ids=1, input_masks=selection)
        model(inference_session=session, frame_idx=0)
        yield selection
        expected = 1
        for result in model.propagate_in_video_iterator(session):
            if result.frame_idx == 0:
                continue
            if result.frame_idx != expected:
                raise RuntimeError('Unexpected video tracking frame order')
            masks = processor.post_process_masks([result.pred_masks],
                      original_sizes=[list(selection.shape)], binarize=False)[0]
            yield (masks.reshape(-1, *selection.shape)[0] > 0).cpu().numpy()
            expected += 1


class Tracker:
    MAX_GAP = 4

    def __init__(self, frame, mask):
        self.mask = mask
        self.gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.misses = self.pose_misses = 0
        self.points = None
        self.last_box = bounds(mask)

    def advance(self, frame, candidate, seconds):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        old_box = bounds(self.mask)
        size = old_box[2:] - old_box[:2]
        new_box = bounds(candidate)
        distance = np.linalg.norm((new_box[:2]+new_box[2:]-old_box[:2]-old_box[2:]) / (2*size))
        ratio = candidate.sum() / self.mask.sum()
        if .2 <= ratio <= 4 and distance <= 1.6:
            self.mask = candidate
            self.misses = 0
        else:
            self.misses += 1
            shift = motion(self.gray, gray, self.mask)
            if shift is None:
                shift = self.velocity
            dx, dy = np.clip(shift, -size, size)
            h, w = gray.shape
            projected = cv2.warpAffine(self.mask.astype(np.uint8),
                                       np.float32([[1,0,dx], [0,1,dy]]),
                                       (w,h), flags=cv2.INTER_NEAREST).astype(bool)
            if self.misses > self.MAX_GAP or projected.sum() < self.mask.sum()*.4:
                raise ValueError(f'Could not follow the selected person at {seconds:.2f}s. '
                                 'Trim around that point or try a shot with a clearer view.')
            self.mask = projected
        self.gray = gray
        delta = bounds(self.mask) - old_box
        self.velocity = .75*(delta[:2]+delta[2:])/2 + .25*self.velocity
        return self.mask

    def pose(self, detection, seconds):
        box = bounds(self.mask)
        if (detection[:17,2] > .2).sum() >= 4:
            self.points = detection.copy()
            self.pose_misses = 0
        elif self.points is not None and self.pose_misses < self.MAX_GAP:
            change = box - self.last_box
            self.points[:,:2] += (change[:2]+change[2:])/2
            self.pose_misses += 1
        else:
            raise ValueError(f'Could not see the selected person’s pose at {seconds:.2f}s. '
                             'Try a shot showing more of their body.')
        self.last_box = box
        return self.points.copy()


def visible_masks(frames, candidates, fps):
    """Bridge short dropouts, but never project a stale person across a long occlusion."""
    tracker = None
    baseline = max(1, candidates[0].sum())
    visible = [mask.sum() > .08*baseline for mask in candidates]
    for i, (frame, candidate) in enumerate(zip(frames, candidates, strict=True)):
        if not visible[i] and (tracker is None or not any(visible[i+1:i+Tracker.MAX_GAP+1])):
            tracker = None
            yield np.zeros_like(candidate)
        elif tracker is None:
            tracker = Tracker(frame, candidate)
            yield candidate
        else:
            yield tracker.advance(frame, candidate if visible[i] else np.zeros_like(candidate), i/fps)
