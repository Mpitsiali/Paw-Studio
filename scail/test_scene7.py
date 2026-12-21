import unittest
import numpy as np
from finish import motion_guide, camera_cast
from scene import place


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((200,300),np.float32)
        self.mask[20:70,125:175] = 1
        self.mask[70:170,95:205] = 1
        self.mask[90:110,45:255] = 1
        self.mask[120:140,130:134] = 0
        self.frame = np.random.default_rng(42).integers(0,256,(200,300,3),np.uint8)

    def test_scale_and_reach(self):
        layout,plate,area = place(self.frame,self.mask,np.zeros_like(self.frame))
        np.testing.assert_array_equal(layout[~area],self.frame[~area])
        self.assertFalse(plate[area].any())
        self.assertTrue(layout[100,52].any())
        self.assertTrue(layout[100,248].any())
        width = layout[40,:,0][area[40]].astype(bool).sum()
        self.assertTrue(29<=width<=33,width)
        with self.assertRaises(ValueError):
            place(self.frame,self.mask*0)

    def test_face(self):
        frame = self.frame.astype(np.float32)/255
        guide = motion_guide(frame,self.mask)
        np.testing.assert_array_equal(guide[25:66,130:170],frame[25:66,130:170])
        self.assertLess(guide[125:155,155:180].std(),.12)
        np.testing.assert_array_equal(guide[self.mask==0],frame[self.mask==0])

    def test_camera(self):
        frame = np.repeat(self.frame[:,:,:1],3,axis=2).astype(np.float32)/255
        frame[:,:,0] *= .93
        tone = camera_cast(frame,frame,self.mask)
        self.assertLess(tone[1,0],0)
        self.assertLessEqual(np.abs(tone).max(),.056)
        self.assertIsNone(camera_cast(frame,frame,self.mask*0))
