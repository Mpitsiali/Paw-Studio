import unittest

import cv2
import numpy as np
from silhouette import extend


class SilhouetteTests(unittest.TestCase):
    def setUp(self):
        self.base = np.zeros((240,320),np.float32)
        self.base[65:210,85:210] = 1
        self.main = self.base.astype(np.uint8)
        cv2.fillPoly(self.main,[np.int32([[85,66],[88,40],[130,66]])],1)
        cv2.fillPoly(self.main,[np.int32([[160,66],[204,40],[209,66]])],1)
        self.other = np.zeros_like(self.main)
        self.other[5:75,121:162] = 1
        self.props = np.zeros_like(self.main,dtype=bool)

    def test_select_foreground_not_background(self):
        result,index = extend(self.base,[self.other,self.main],self.props)
        self.assertEqual(index,1)
        self.assertEqual(result[46,90],1)
        self.assertEqual(result[46,202],1)
        self.assertEqual(result[42,145],0)
        self.assertTrue((result>=self.base).all())

    def test_occlusion_and_holes(self):
        self.props[40:80,160:220] = True
        self.props[90:140,120:126] = True
        self.base[self.props] = 0
        result,_ = extend(self.base,[self.main],self.props)
        self.assertFalse(result[self.props].any())
        self.assertEqual(result[46,90],1)
        hidden,_ = extend(self.base*0,[self.main],self.props)
        self.assertFalse(hidden.any())

    def test_fallback(self):
        for choices in ([],[self.other],[self.main,self.main.copy()],[np.ones_like(self.main)]):
            result,index = extend(self.base,choices,self.props)
            self.assertIsNone(index)
            np.testing.assert_array_equal(result,self.base)

    def test_merged_background(self):
        # A merged track may contain a separate protrusion between the ears.
        merged = self.main.copy()
        merged[5:75,136:154] = 1
        result,_ = extend(self.base,[merged],self.props)
        self.assertEqual(result[20,145],0)
        self.assertEqual(result[46,90],1)

    def test_ears_joined_to_large_background(self):
        # If both ears touch the false detection, reject the whole extension.
        merged = self.main.copy()
        merged[5:75,108:180] = 1
        result,_ = extend(self.base,[merged],self.props)
        np.testing.assert_array_equal(result,self.base)

    def test_tall_ears_on_partially_visible_subject(self):
        base = np.zeros((512,672),np.float32)
        base[130:250,260:390] = 1
        pet = base.astype(np.uint8)
        for x in (260,350):
            cv2.fillPoly(pet,[np.int32([[x,130],[x+10,75],[x+40,130]])],1)
        result,_ = extend(base,[pet],np.zeros_like(pet,dtype=bool))
        self.assertEqual(result[80,270],1)
        self.assertEqual(result[80,360],1)

    def test_lower_resolution(self):
        result,_ = extend(self.base,[self.main[::2,::2]],self.props)
        self.assertEqual(result[46,90],1)


if __name__ == '__main__':
    unittest.main()
