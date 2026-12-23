"""Finds speech cut in the middle of a word: the source is still speaking just outside the slice that was used.

  python cut_scan.py timeline.json

timeline.json is a list of slices: [{"id": "S01", "audio": "voice.wav", "start": 0.5, "length": 2.4}, ...]
Audio paths are relative to the timeline file. Exit code: 0 clean, 1 suspicious cuts.
"""
import functools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 48000
WINDOW = 0.08     # seconds looked at just outside each edge
MARGIN_DB = 10    # an edge is suspicious when that window is less than this much quieter than the slice


@functools.lru_cache(maxsize=None)
def load(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32)


def db(x):
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)) if len(x) else -99.0


def scan(timeline):
    """Returns [(slice id, 'start' or 'end', source time, level outside, level inside), ...]."""
    timeline = Path(timeline)
    found = []
    for s in json.loads(timeline.read_text(encoding="utf-8")):
        y = load(timeline.parent / s["audio"])
        a, b = s["start"], s["start"] + s["length"]
        inside = db(y[int(a * SR):int(b * SR)])
        for t, edge, w in ((a, "start", y[max(0, int((a - WINDOW) * SR)):int(a * SR)]),
                           (b, "end", y[int(b * SR):int((b + WINDOW) * SR)])):
            if db(w) > inside - MARGIN_DB:
                found.append((s["id"], edge, t, db(w), inside))
    return found


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cuts = scan(sys.argv[1])
    for sid, edge, t, out, inside in cuts:
        print(f"{sid} {edge} at {t:.2f}s: speech continues at {out:.1f} dB (slice {inside:.1f} dB)")
    print("suspicious cuts:", len(cuts))
    sys.exit(1 if cuts else 0)
