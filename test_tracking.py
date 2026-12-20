import unittest
import numpy as np
from tracking import Tracker


class TrackingTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((140,320,3), np.uint8)
        self.mask = np.zeros(self.frame.shape[:2], bool)
        self.mask[20:120,50:100] = True
        self.empty = np.zeros_like(self.mask)
        self.tracker = Tracker(self.frame, self.mask)

    def test_motion_beyond_old_overlap_cutoff(self):
        moved = np.roll(self.mask, 50, axis=1)
        self.assertTrue(np.array_equal(self.tracker.advance(self.frame, moved, .08), moved))

    def test_brief_gap_and_recovery(self):
        for i in range(4):
            self.assertTrue(self.tracker.advance(self.frame, self.empty, i/12).any())
        self.tracker.advance(self.frame, self.mask, .42)
        self.assertEqual(self.tracker.misses, 0)

    def test_distant_person_and_gap_limit(self):
        for i in range(4):
            result = self.tracker.advance(self.frame, np.roll(self.mask, 200, axis=1), i/12)
            self.assertTrue(np.array_equal(result, self.mask))
        with self.assertRaisesRegex(ValueError, '0.42s'):
            self.tracker.advance(self.frame, self.empty, 5/12)

    def test_pose_gap_follows_subject(self):
        pose = dict(boxes=np.array([[50,20,100,120]]), keypoints=np.ones((1,17,3), np.float32))
        self.tracker.pose(pose, 0)
        self.tracker.advance(self.frame, np.roll(self.mask, 20, axis=1), .08)
        points = self.tracker.pose(dict(boxes=np.array([[210,20,270,120]])), .08)
        self.assertEqual(points[0], [21,1])
