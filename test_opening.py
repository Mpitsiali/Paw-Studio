import unittest
from types import SimpleNamespace
import numpy as np
from PIL import Image
from scene_reference import condition_opening, opening_edit


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new('RGB',(160,120),'blue')
        self.mask = np.zeros((120,160),bool)
        self.mask[25:100,48:112] = True
        self.front = np.zeros_like(self.mask)
        self.front[60:86,60:100] = True

    def test_props_and_surroundings_preserved(self):
        def fake(**kwargs):
            self.assertEqual(len(kwargs['image']),2)
            self.assertIn('Seated',kwargs['prompt'])
            return SimpleNamespace(images=[Image.new('RGB',(160,120),'red')])
        output = opening_edit(self.frame,self.mask,self.front,True,[self.frame],fake)
        self.assertEqual(output.getpixel((80,45)),(255,0,0))
        self.assertEqual(output.getpixel((80,65)),(0,0,255))
        self.assertEqual(output.getpixel((3,3)),(0,0,255))

    def test_no_selection_skips_editor(self):
        with self.assertRaises(ValueError):
            opening_edit(self.frame, self.mask*False, self.front, False, [], None)

    def test_guide_changes_only_opening(self):
        inputs = {'background_video':[None,self.frame],'mask_video':[None,self.frame]}
        ref, opening = condition_opening(self.frame,self.mask,inputs,(128,96))
        self.assertEqual(ref.size,(128,96))
        self.assertIs(opening,inputs['background_video'][0])
        self.assertIsNone(inputs['mask_video'][0].getbbox())
        self.assertIs(inputs['mask_video'][1],self.frame)
        self.assertIs(inputs['background_video'][1],self.frame)
