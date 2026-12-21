import unittest
import cv2
import numpy as np
from finish import camera_match, composite, motion_guide


class CoatTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((256,320),np.float32)
        self.mask[30:230,75:245] = 1
        self.mask[90:180,210:216] = 0
        self.mask[65:69,32:80] = 1
        self.raw = np.random.default_rng(42).random((256,320,3),dtype=np.float32)
        self.src = cv2.GaussianBlur(self.raw,(7,7),1.2)

    def test_motion_guide(self):
        guide = motion_guide(self.raw,self.mask,protect_head=False)
        np.testing.assert_array_equal(guide[self.mask==0],self.raw[self.mask==0])
        np.testing.assert_array_equal(guide[65:69,32:70],self.raw[65:69,32:70])
        self.assertLess(guide[75:145,100:170].std(),.2*self.raw[75:145,100:170].std())

    def test_detail_and_edges(self):
        amount = camera_match(self.src,self.raw,self.mask)
        self.assertGreater(amount,.1)
        self.assertEqual(camera_match(self.raw,self.src,self.mask),0)
        self.assertEqual(camera_match(self.src,self.src,self.mask),0)
        self.assertIsNone(camera_match(self.src,self.raw,self.mask*0))
        tone = np.zeros((2,3),np.float32)
        out = composite(self.src,self.raw,self.mask,tone,amount)
        np.testing.assert_array_equal(out[self.mask==0],self.src[self.mask==0])
        normal = composite(self.src,self.raw,self.mask,tone)
        np.testing.assert_array_equal(out[30],normal[30])
        self.assertLess(out[75:145,100:170].std(),normal[75:145,100:170].std())


if __name__ == '__main__':
    unittest.main()
