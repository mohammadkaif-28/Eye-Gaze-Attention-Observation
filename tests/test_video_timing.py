from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import av
import numpy as np
from gaze.core import Observation, Timeline, summarize
from gaze.video import camera_frames, saved_frames


class BufferedCamera:
    def __init__(self):self.reads=0;self.released=False
    def isOpened(self):return True
    def set(self,*args):return True
    def read(self):
        self.reads+=1
        return True,np.full((60,80,3),self.reads,dtype=np.uint8)
    def release(self):self.released=True


def captured_frames(offsets_ns):
    camera=BufferedCamera()
    timestamps=[10_000_000_000+n for n in offsets_ns]
    with patch("gaze.video.cv2.VideoCapture",return_value=camera), \
         patch("gaze.video.time.perf_counter_ns",side_effect=timestamps), \
         patch("gaze.video.time.monotonic",return_value=100.):
        frames=list(camera_frames(0,lambda:camera.reads>=len(timestamps)))
    return frames,camera


class VideoTimingTests(unittest.TestCase):
    def test_buffered_startup_has_positive_nonoverlapping_intervals(self):
        frames,camera=captured_frames([0,1_000_000,40_000_000])
        timeline=Timeline(0)
        for start,end,frame in frames:
            self.assertGreater(end,start)
            timeline.add(start,end,Observation("left","valid",.8))
        self.assertEqual([round(f[0]*1000) for f in frames],[0,1,40])
        self.assertTrue(camera.released)

    def test_same_millisecond_frames_coalesce_instead_of_inventing_time(self):
        frames,_=captured_frames([0,0,100_000,900_000,20_000_000])
        self.assertEqual([round(f[0]*1000) for f in frames],[0,20])
        self.assertEqual(int(frames[0][2][0,0,0]),4)
        self.assertAlmostEqual(frames[0][1],.02)

    def test_capture_stall_stays_unavailable(self):
        frames,_=captured_frames([0,500_000_000,550_000_000])
        timeline=Timeline(0)
        for start,end,frame in frames:timeline.add(start,end,Observation("left","valid",.8))
        result=summarize(timeline.finish())
        self.assertAlmostEqual(result["unavailable_duration"],.4)

    def test_recording_roundtrip_accepts_buffered_frames(self):
        frames,_=captured_frames([0,0,100_000,1_000_000,35_000_000,500_000_000])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"timing.mp4"
            with av.open(str(path),mode="w") as container:
                stream=container.add_stream("mpeg4",rate=30)
                stream.width,stream.height=80,60;stream.pix_fmt="yuv420p"
                stream.time_base=stream.codec_context.time_base=Fraction(1,1000)
                for start,end,frame in frames:
                    encoded=av.VideoFrame.from_ndarray(frame,format="bgr24")
                    encoded.pts=round(start*1000);encoded.time_base=Fraction(1,1000)
                    for packet in stream.encode(encoded):container.mux(packet)
                for packet in stream.encode():container.mux(packet)
            decoded=list(saved_frames(path))
            self.assertEqual(len(decoded),len(frames))
            for actual,expected in zip(decoded,frames):self.assertAlmostEqual(actual[0],expected[0],places=4)

    def test_gui_worker_records_buffered_frames_without_timeline_error(self):
        from PySide6.QtCore import QCoreApplication
        from gaze.ui import Worker
        app=QCoreApplication.instance() or QCoreApplication([])
        class FixedEstimator:
            def __init__(self,*args):pass
            def process(self,frame,start):return Observation("left","valid",.8),frame
            def model_metadata(self):return {}
            def diagnostic_status(self):return ""
            def close(self):pass
        camera=BufferedCamera()
        clock=[10_000_000_000+n for n in (0,0,100_000,1_000_000,40_000_000,540_000_000)]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);recording=root/"recording.mp4"
            worker=Worker(root,0,None,recording)
            worker.isInterruptionRequested=lambda:camera.reads>=len(clock)
            results=[]
            worker.result.connect(lambda intervals,metadata,error:results.append((intervals,metadata,error)))
            with patch("gaze.video.cv2.VideoCapture",return_value=camera), \
                 patch("gaze.video.time.perf_counter_ns",side_effect=clock), \
                 patch("gaze.video.time.monotonic",return_value=100.), \
                 patch("gaze.ui.Estimator",FixedEstimator):
                worker.run()
            self.assertEqual(len(results),1)
            self.assertEqual(results[0][2],"")
            self.assertGreater(len(results[0][0]),0)
            self.assertEqual(len(list(saved_frames(recording))),results[0][1]["processed_frames"])
            self.assertTrue(camera.released)


if __name__=="__main__":unittest.main()
