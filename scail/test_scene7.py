import unittest
import numpy as np
from finish import motion_guide, camera_cast
from scene import layout, restore, subject_mask


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((200,300),np.float32)
        self.mask[20:70,125:175] = 1
        self.mask[70:170,95:205] = 1
        self.mask[90:110,45:255] = 1
        self.mask[120:140,130:134] = 0
        self.frame = np.random.default_rng(42).integers(0,256,(200,300,3),np.uint8)

    def test_framings(self):
        for h,w,rect,word in [(480,270,(15,92,55,245),'stance'),
                              (270,480,(365,20,470,270),'cropped'),
                              (240,240,(12,0,222,230),'close'),
                              (360,640,(220,75,440,275),'stance')]:
            with self.subTest(shape=(h,w)):
                x,y,r,b=rect
                mask=np.zeros((h,w),np.float32)
                mask[y:b,x:r]=1
                mask[y+34:y+44,x:r]=0
                frame=np.random.default_rng(h).integers(0,200,(h,w,3),np.uint8)
                area=subject_mask(frame,mask)
                guide,box,instruction=layout(frame,area)
                self.assertIn(word,instruction)
                np.testing.assert_array_equal(guide[~area[box]],frame[box][~area[box]])
                result=restore(frame,area,box,np.full((112,128,3),255,np.uint8))
                np.testing.assert_array_equal(result[~area],frame[~area])
                self.assertTrue((result[area]==255).all())

    def test_letterbox(self):
        for axis in (0,1):
            frame=self.frame.swapaxes(axis,0)
            mask=self.mask.swapaxes(axis,0)
            pad=[(0,0),(0,0)]
            pad[axis]=(50,50)
            np.testing.assert_array_equal(subject_mask(frame,np.pad(mask,pad)),mask>0)

    def test_empty(self):
        with self.assertRaises(ValueError):
            subject_mask(self.frame,self.mask*0)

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
