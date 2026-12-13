"""Optional offline qualification with known projected calibration targets."""
import importlib.util
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import numpy as np
import cv2
spec=importlib.util.spec_from_file_location("calibration",Path(__file__).resolve().parents[1]/"tools/calibrate-camera.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class TestCalibration(unittest.TestCase):
    def test_projected_views(self):
        size=(640,480);cols,rows=9,6
        obj=m.board_points(cols,rows,.025)
        k=np.array([[520.,0,318.],[0,525.,242.],[0,0,1.]])
        d=np.array([-.13,.035,.001,-.002,0.])
        rng=np.random.default_rng(7)
        views=[]
        for i in range(16):
            r=rng.uniform(-.35,.35,3)
            t=np.array([rng.uniform(-.12,.01),rng.uniform(-.08,.01),rng.uniform(.30,.65)])
            corners=cv2.projectPoints(obj,r,t,k,d)[0]
            if (corners[:,:,0]>4).all() and (corners[:,:,0]<636).all() and (corners[:,:,1]>4).all() and (corners[:,:,1]<476).all():views.append(corners)
        self.assertGreaterEqual(len(views),8)
        profile,rms=m.fit(size,obj,views)
        self.assertLess(rms,.01)
        self.assertLess(abs(profile[2]-520),2)
        self.assertLess(abs(profile[3]-525),2)
        self.assertLess(abs(profile[6]+.13),.02)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"camera.sightcam"
            m.save(path,profile)
            self.assertEqual(path.read_text().split()[0],"SIGHT_CAMERA_V1")
            with self.assertRaises(FileExistsError):m.save(path,profile)
        with self.assertRaises(ValueError):m.fit(size,obj,[views[0]]*8)
    def test_stereo_fit(self):
        size=(640,480);obj=m.board_points(9,6,.025)
        k=np.array([[520.,0,320.],[0,525.,240.],[0,0,1.]])
        kr=k.copy();kr[1,2]+=4
        rng=np.random.default_rng(3);left=[];right=[]
        for _ in range(20):
            r=rng.uniform(-.35,.35,3)
            t=np.array([rng.uniform(-.09,-.02),rng.uniform(-.08,.01),rng.uniform(.48,.8)])
            l=cv2.projectPoints(obj,r,t,k,np.zeros(5))[0]
            rr=cv2.projectPoints(obj,r,t+np.array([-.10,0.,0.]),kr,np.zeros(5))[0]
            if all((v[:,:,0]>4).all() and (v[:,:,0]<636).all() and (v[:,:,1]>4).all() and (v[:,:,1]<476).all() for v in (l,rr)):
                left.append(l);right.append(rr)
        profile,rms=m.fit_stereo(size,obj,left,right)
        self.assertLess(rms,.02)
        self.assertLess(abs(profile[-3]+.1),.002)
        self.assertLess(abs(profile[-2]),.002)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"rig.sightstereo";m.save_stereo(path,profile)
            self.assertEqual(path.read_text().split()[0],"SIGHT_STEREO_V1")
            self.assertEqual(len(path.read_text().split()),33)
        with self.assertRaises(ValueError):m.fit_stereo(size,obj,right,left)
        with self.assertRaises(ValueError):m.fit_stereo(size,obj,left,right[:-1])
    def test_checkerboard(self):
        board=np.zeros((7*40,10*40),np.uint8)
        for y in range(7):
            for x in range(10):
                board[y*40:(y+1)*40,x*40:(x+1)*40]=255*((x+y)%2)
        canvas=np.full((480,640),127,np.uint8);canvas[80:360,120:520]=board
        corners=m.detect(canvas,9,6)
        self.assertEqual(corners.shape,(54,1,2))
        self.assertIsNone(m.detect(np.full_like(canvas,127),9,6))
    def test_cli_from_photos(self):
        size=(640,480)
        k=np.array([[520.,0,320.],[0,525.,240.],[0,0,1.]])
        square=.025
        board=np.zeros((7*40,10*40),np.uint8)
        for y in range(7):
            for x in range(10):
                board[y*40:(y+1)*40,x*40:(x+1)*40]=255*((x+y)%2)
        outer=np.array([[-square,-square,0],[9*square,-square,0],[9*square,6*square,0],[-square,6*square,0]],np.float32)
        original=np.array([[0,0],[399,0],[399,279],[0,279]],np.float32)
        rng=np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);images=[];right=[]
            for i in range(20):
                r=rng.uniform(-.38,.38,3)
                t=np.array([rng.uniform(-.16,-.045),rng.uniform(-.10,-.025),rng.uniform(.42,.72)])
                pixels=cv2.projectPoints(outer,r,t,k,np.zeros(5))[0].reshape(4,2).astype(np.float32)
                if not ((pixels[:,0]>8).all() and (pixels[:,0]<632).all() and (pixels[:,1]>8).all() and (pixels[:,1]<472).all()):continue
                right_pixels=cv2.projectPoints(outer,r,t+np.array([-.10,0.,0.]),k,np.zeros(5))[0].reshape(4,2).astype(np.float32)
                if not ((right_pixels[:,0]>8).all() and (right_pixels[:,0]<632).all() and (right_pixels[:,1]>8).all() and (right_pixels[:,1]<472).all()):continue
                right_path=root/f"right-{i}.png"
                right_warp=cv2.getPerspectiveTransform(original,right_pixels)
                self.assertTrue(cv2.imwrite(str(right_path),cv2.warpPerspective(board,right_warp,size,borderMode=cv2.BORDER_CONSTANT,borderValue=127)))
                right.append(right_path)
                warp=cv2.getPerspectiveTransform(original,pixels)
                image=cv2.warpPerspective(board,warp,size,borderMode=cv2.BORDER_CONSTANT,borderValue=127)
                path=root/f"view-{i}.png"
                self.assertTrue(cv2.imwrite(str(path),image));images.append(path)
            self.assertGreaterEqual(len(images),8)
            out=root/"camera.sightcam"
            run=subprocess.run([sys.executable,str(Path(m.__file__)),*map(str,images),"--columns","9","--rows","6","--square-m",".025","--output",str(out)],capture_output=True,text=True,timeout=60)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            fields=out.read_text().split()
            self.assertEqual(fields[:3],["SIGHT_CAMERA_V1","640","480"])
            self.assertLess(abs(float(fields[3])-520),12)
            self.assertLess(abs(float(fields[4])-525),12)
            rig=root/"rig.sightstereo"
            run=subprocess.run([sys.executable,str(Path(m.__file__)),*map(str,images),"--right",*map(str,right),"--columns","9","--rows","6","--square-m",".025","--output",str(rig)],capture_output=True,text=True,timeout=60)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            fields=rig.read_text().split()
            self.assertEqual(fields[:3],["SIGHT_STEREO_V1","640","480"])
            self.assertLess(abs(float(fields[-3])+.1),.006)
if __name__=="__main__":unittest.main()
