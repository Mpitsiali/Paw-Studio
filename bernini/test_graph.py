import json
from pathlib import Path
import unittest
import numpy as np
import engine
import graph


class GraphTests(unittest.TestCase):
    def test_manifest(self):
        expected={k.split('/',1)[1] for k in json.loads(Path('files.json').read_text())}
        used=set()
        for g in graph.examples():
            for node in g.values():
                for key,val in node['inputs'].items():
                    if isinstance(val,list):
                        self.assertIn(val[0],g)
                    if isinstance(val,str) and val.endswith('.safetensors') and key!='body_model':
                        used.add(val)
        self.assertEqual(expected,used)

    def test_reference_edit(self):
        for plan in graph.examples()[1:]:
            cond=plan['11']['inputs']
            self.assertEqual(cond['source_video'],['1',0])
            self.assertNotIn('reference_video',cond)
            self.assertEqual(cond['reference_images.reference_image_0'],['30',0])
            self.assertEqual(plan['14']['inputs']['latent_image'],['11',2])
            self.assertEqual(plan['15']['inputs']['latent_image'],['14',0])
            self.assertFalse(plan['15']['inputs']['add_noise'])
            self.assertEqual(plan['9']['inputs']['step']*2,plan['8']['inputs']['steps'])
        self.assertEqual(graph.examples()[2]['11']['inputs']['reference_images.reference_image_3'],['33',0])
        self.assertNotIn('12',graph.examples()[-1])

    def test_windows(self):
        for n in range(12,241):
            end=0
            for start,size in engine.windows(n):
                self.assertEqual(start,end-5 if end else 0)
                self.assertTrue(size%4==1 and 5<=size<=81)
                end=start+size
            self.assertTrue(n<=end<n+4)

    def test_selection(self):
        plan=graph.tracking('test',640,384,25,[.1,.8],(1280,720))
        anchor=json.loads(plan['2']['inputs']['bindings'])[0]['anchors'][0]
        self.assertEqual((anchor['frame_width'],anchor['frame_height']),(1280,720))
        mask=np.zeros((100,200),np.uint8)
        mask[20:90,145:190]=255
        self.assertIn('right',engine.location(mask))
        src=np.zeros((100,200,3),np.uint8)
        out=engine.blend(src,src+200,mask)
        self.assertFalse(out[:,:130].any())
        self.assertTrue((out[40,160]==200).all())
        with self.assertRaises(ValueError):
            engine.location(mask*0)

    def test_sizes(self):
        for quality in ('Draft','Standard','High'):
            for w,h in ((720,536),(1920,1080),(540,960),(720,720)):
                a,b=engine.dimensions(w,h,quality)
                self.assertEqual((a%16,b%16),(0,0))
                self.assertLess(abs((a/b)/(w/h)-1),.05)
