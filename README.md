# Video quality gates

Command-line checks that run on generated video before a person looks at it. Each one looks for a single defect that
is easy to miss when you review many clips, and returns an exit code, so a render script can stop or retry.

| Script | Finds |
|---|---|
| `lipsync_gate.py` | lips moving before, between or after the words; speech over a closed mouth; a listener whose mouth moves |
| `mouthcheck.py` | mouth opened unnaturally wide; lips that do not follow the loudness of the voice |
| `dupcheck.py` | the same frame used twice, inside one video or across several |
| `cut_scan.py` | an audio cut in the middle of a word |

## Setup

Needs Python 3.10+ and `ffmpeg` / `ffprobe` on PATH.

```
pip install -r requirements.txt
```

The two face checks also need the MediaPipe Face Landmarker model. It is not included here: download
`face_landmarker.task` from the [MediaPipe page](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
and put it next to the scripts, or set `FACE_LANDMARKER` to its path.

## Usage

```
python lipsync_gate.py clip.mp4 0 3.2 voice.wav     # a speaking shot, seconds 0 to 3.2
python lipsync_gate.py clip.mp4 0 3.2 silent        # a listener: the mouth must stay still
python mouthcheck.py clip.mp4 another.mp4
python mouthcheck.py --ref natural_footage.mp4      # measure real footage to choose your limits
python dupcheck.py episode1.mp4 episode2.mp4
python cut_scan.py timeline.json                    # format: examples/timeline.json
```

Exit code 0 means pass and 1 means a defect was found. `lipsync_gate.py` returns 2 when there is no face to judge.

## How the lip check works

1. MediaPipe gives the inner-lip gap on every frame, divided by face height so that shot size does not matter.
2. A speech detector based on energy marks where the voice sounds in the shot's own audio track.
3. The two timelines are compared, and every mismatch is reported with its start, end and type.

`mouthcheck.py` calls a mouth too wide when the lip gap and MediaPipe's `jawOpen` score agree, or when one of them is
far out. Each measure alone is misled by head pose.

## Limits

- Clips are expected at 24 fps.
- The thresholds are starting values, not universal ones. Change them through the environment variables at the top of
  each script.
- The speech detector works on loudness, so music or noise in the voice track will confuse it. Use a clean voice stem.
- `dupcheck.py` can report a nearly still shot as a repeat. It compares frames at the same crop, so a
  shot reused with a different zoom is not found.

## Tests

```
python -m unittest discover tests
```

The tests build their own small videos and sounds with ffmpeg. For the lip gate they supply the lip curve directly,
so they need neither the model nor MediaPipe.
