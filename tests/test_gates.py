"""Offline tests on synthetic clips. They need ffmpeg and numpy, but not MediaPipe: the lip-gap curve is supplied."""
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cut_scan  # noqa: E402
import dupcheck  # noqa: E402
import lipsync_gate as gate  # noqa: E402

FPS = 24


def write_voice(path, spans, seconds, sr=16000):
    """A 300 Hz tone inside each (start, end) span, silence elsewhere."""
    t = np.arange(int(seconds * sr)) / sr
    on = np.zeros_like(t)
    for a, b in spans:
        on[(t >= a) & (t < b)] = 0.5
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, sr, 0, "NONE", ""))
        w.writeframes((on * np.sin(2 * np.pi * 300 * t) * 32767).astype("<i2").tobytes())


def lips(spans, seconds):
    """Lip gap per frame: open-close movement inside the spans, closed elsewhere."""
    t = np.arange(int(seconds * FPS)) / FPS
    g = np.full(len(t), 0.005)
    for a, b in spans:
        m = (t >= a) & (t < b)
        g[m] = 0.05 + 0.03 * np.sin(2 * np.pi * 4 * t[m])
    return g


class Temp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class LipSync(Temp):
    def kinds(self, mouth, voice):
        original = gate.gaps
        self.addCleanup(setattr, gate, "gaps", original)
        gate.gaps = lambda video: lips(mouth, 4)
        audio = None
        if voice is not None:
            audio = str(self.dir / "voice.wav")
            write_voice(audio, voice, 4)
        return {issue[2] for issue in gate.check("clip.mp4", 0, 4, audio)["issues"]}

    def test_matching_lips_pass(self):
        self.assertEqual(self.kinds([(1, 3)], [(1, 3)]), set())

    def test_lips_before_the_voice(self):
        self.assertIn("lips_before_voice", self.kinds([(0.3, 3)], [(1, 3)]))

    def test_lips_after_the_voice(self):
        self.assertIn("lips_after_voice", self.kinds([(1, 3.7)], [(1, 3)]))

    def test_voice_over_a_still_mouth(self):
        self.assertIn("voice_without_lips", self.kinds([(1, 2)], [(1, 3)]))

    def test_listener_must_not_talk(self):
        self.assertEqual(self.kinds([(1, 2)], None), {"silent_lips"})
        self.assertEqual(self.kinds([], None), set())


class Duplicates(Temp):
    def clip(self, name, start):
        path = str(self.dir / name)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "mandelbrot=size=128x228:rate=24", "-ss", str(start),
                        "-frames:v", "12", "-c:v", "ffv1", path], check=True)
        return path

    def test_new_frames_pass_and_a_reused_shot_is_found(self):
        a, b = self.clip("a.mkv", 0), self.clip("b.mkv", 2)
        self.assertEqual(dupcheck.scan([a, b])[1], [])
        self.assertEqual(len(dupcheck.scan([a, b, self.clip("again.mkv", 0)])[1]), 12)

    def test_unreadable_video_is_an_error_not_a_pass(self):
        with self.assertRaises(RuntimeError):
            dupcheck.scan([str(self.dir / "missing.mp4")])


class Cuts(Temp):
    def test_cut_inside_speech(self):
        write_voice(self.dir / "voice.wav", [(1, 3)], 4)
        timeline = self.dir / "timeline.json"
        timeline.write_text(json.dumps([
            {"id": "clean", "audio": "voice.wav", "start": 0.9, "length": 2.2},
            {"id": "cut", "audio": "voice.wav", "start": 0.9, "length": 1.5}]))
        self.assertEqual([c[:2] for c in cut_scan.scan(timeline)], [("cut", "end")])


if __name__ == "__main__":
    unittest.main()
