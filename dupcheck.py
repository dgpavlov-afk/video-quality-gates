"""Finds repeated frames in finished videos: inside one video and between several.

Every frame is shrunk to 64x114 grey and quantised, so encoder noise does not hide a repeat, then hashed. Frames that
stand still are counted separately. Exit code: 0 no repeats, 1 repeats found.

  python dupcheck.py video.mp4 [more.mp4 ...]
"""
import collections
import hashlib
import subprocess
import sys

import numpy as np

W, H = 64, 114


def frames(path):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while len(raw := p.stdout.read(W * H)) == W * H:
            yield np.frombuffer(raw, np.uint8)
    if p.returncode:
        raise RuntimeError(f"ffmpeg could not read {path}")


def scan(paths):
    """Returns ({path: (frames, frozen frames)}, [[(path, frame), ...] per repeated picture])."""
    seen, stats = collections.defaultdict(list), {}
    for path in paths:
        n = frozen = 0
        prev = None
        for frame in frames(path):
            if prev is not None and np.abs(frame.astype(int) - prev).max() <= 1:
                frozen += 1
            prev = frame.astype(int)
            seen[hashlib.md5((frame // 4).tobytes()).hexdigest()].append((path, n))
            n += 1
        stats[path] = (n, frozen)
    return stats, [group for group in seen.values() if len(group) > 1]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    stats, repeats = scan(sys.argv[1:])
    for path, (n, frozen) in stats.items():
        print(f"{path}: {n} frames, {frozen} practically identical to the previous one")
    for group in repeats[:15]:
        print("REPEAT", group[:4])
    print("repeated frame groups:", len(repeats))
    sys.exit(1 if repeats else 0)
