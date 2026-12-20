import unittest

import numpy as np

from foreground import edit_region, mic_mask, seated_scene, microphones
from tracking import visible_masks


class SceneTests(unittest.TestCase):
    def test_props_stay_in_front(self):
        target = np.zeros((128,128), bool)
        target[20:100,20:100] = True
        paper = np.zeros_like(target)
        paper[40:80,40:90] = True
        region = edit_region(target, paper)
        self.assertFalse(region[paper].any())
        self.assertTrue(region[30,30])
        self.assertFalse(edit_region(np.zeros_like(target),paper).any())

    def test_hidden_then_returns(self):
        frame = np.zeros((100,100,3), np.uint8)
        m = np.zeros((100,100),bool)
        m[20:80,10:60] = True
        stream = [m]*8+[np.zeros_like(m)]*42+[m]*3
        masks = list(visible_masks([frame]*len(stream),stream,25))
        self.assertTrue(all(not mask.any() for mask in masks[8:-3]))
        self.assertTrue(np.array_equal(masks[-1],m))

    def test_mic_pair_requires_persistence(self):
        frame = np.zeros((480,720,3), np.uint8)
        frame[280:285,300:305] = [230,0,85]
        frame[280:285,360:365] = [230,0,85]
        self.assertTrue(mic_mask(frame.shape[:2],microphones([frame]*5)[0]).any())
        self.assertFalse(any(microphones([frame]+[frame*0]*4)))

    def test_posture(self):
        joints = np.ones((8,133,3),np.float32)
        self.assertFalse(seated_scene(joints,[None]*8))
        joints[:,13:17,2] = 0
        self.assertTrue(seated_scene(joints,[None]*8))
