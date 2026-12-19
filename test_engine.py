import unittest
import tempfile
import subprocess
from pathlib import Path
from PIL import Image
from engine import analyze, synthetic, residual, frames


class MediaTests(unittest.TestCase):
    def test_flat_frame(self):
        mean,_,heat=residual(Image.new('RGB',(32,32),'white'))
        self.assertLess(mean,1)
        self.assertEqual(heat.size,(32,32))

    def test_no_untrained_score(self):
        self.assertEqual(analyze([], '', 'Artifact inspection')['rows'][0][-1],'Unscored')

    def test_video(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'frame.png'
            output=Path(d)/'test.mp4'
            synthetic().save(source)
            subprocess.run(['ffmpeg','-v','error','-loop','1','-framerate','4','-i',str(source),
                            '-t','3','-c:v','mpeg4',str(output)],check=True)
            self.assertEqual(len(frames([('test.mp4',output.read_bytes())])),3)
