"""Synthetic format and geometry smoke tests (not model accuracy tests)."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import cv2
from inspection import load_case, extract_regions, manual_register, inspect, save_results


class InspectionSmokeTests(unittest.TestCase):
    def test_red_channel_and_nonmatching_json_key(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            fg=np.zeros((200,200,3),dtype=np.uint8)
            bg=np.zeros((200,200,3),dtype=np.uint8)
            cv2.rectangle(bg,(50,50),(150,150),(150,150,150),-1)
            cv2.imwrite(str(p/'BG_00.png'),bg)
            cv2.imwrite(str(p/'FG_00.png'),fg)
            mask=np.zeros((200,200,3),dtype=np.uint8)
            mask[50:150,50:150,2]=1 # RGB red channel is BGR index 2
            cv2.imwrite(str(p/'Mask_00_00.bmp'),mask)
            (p/'0000.json').write_text(json.dumps({'some_different_name.bmp':[
                {'Name':'Box','StencilValue':1},{'Name':'Hidden nut','StencilValue':2}]}))
            case=load_case(p)
            regs=extract_regions(case)
            self.assertEqual(regs[0]['visible_pixels'],10000)
            self.assertTrue(regs[0]['testable'])
            self.assertFalse(regs[1]['testable'])
            H,_=manual_register([[0,0],[199,0],[199,199],[0,199]],[[0,0],[199,0],[199,199],[0,199]])
            result=inspect(case,H)
            self.assertEqual(result['parts'][1]['status'],'NOT_VISIBLE_IN_CAD')
            out=save_results(case,result,p/'outputs')
            self.assertTrue((out/'inspection.csv').exists())
            self.assertTrue((out/'annotated_real.png').exists())

    def test_unaligned_wont_invent_missing_parts(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            rgb=np.zeros((128,128,3),dtype=np.uint8)
            mask=np.zeros_like(rgb);mask[20:60,20:60,2]=11
            cv2.imwrite(str(p/'BG_00.png'),rgb)
            cv2.imwrite(str(p/'FG_00.png'),rgb)
            cv2.imwrite(str(p/'Mask_00_00.bmp'),mask)
            (p/'0000.json').write_text(json.dumps({'mask.bmp':[{'Name':'part','StencilValue':11}]}))
            x=inspect(load_case(p),None)
            self.assertEqual(x['parts'][0]['status'],'NEEDS_ALIGNMENT')
            self.assertEqual(x['counts']['ABSENT'],0)

if __name__=='__main__':unittest.main()
