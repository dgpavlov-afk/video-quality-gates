"""Checks how wide a generated face opens its mouth and whether the lips follow the voice.

Mouth opening is the inner-lip gap (landmarks 13 and 14) divided by face height (10 to 152), plus MediaPipe's jawOpen
score, which copes better with a turned head. The limits are starting values: measure footage you consider natural
with --ref and set your own through the environment variables below.

  python mouthcheck.py clip.mp4 [more ...]     one PASS/FAIL line per clip, exit code 1 if any fails
  python mouthcheck.py --ref reference.mp4     distribution of mouth opening in a reference video
"""
import sys, os, subprocess, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("FACE_LANDMARKER", os.path.join(HERE, "face_landmarker.task"))
LIMIT = float(os.environ.get("MOUTH_LIMIT", "0.085"))   # p98 lip gap / face height
_lm = None
def _landmarker():
    global _lm
    if _lm is None:
        from mediapipe.tasks import python as mpt   # imported here so the rest works without MediaPipe
        from mediapipe.tasks.python import vision
        _lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_buffer=open(MODEL, "rb").read()),
            running_mode=vision.RunningMode.IMAGE, num_faces=4, min_face_detection_confidence=0.4,
            output_face_blendshapes=True))
    return _lm

def frames(path, step=2, w=960):
    """every step-th frame, scaled to width w (RGB)"""
    h = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                     "-of", "csv=p=0", path]).decode().strip().split(",")[1])
    W0 = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width",
                                      "-of", "csv=p=0", path]).decode().strip())
    hh = int(round(h * w / W0 / 2)) * 2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select='not(mod(n\\,{step}))',scale={w}:{hh}", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = 0
    while True:
        b = p.stdout.read(w * hh * 3)
        if len(b) < w * hh * 3: break
        yield n * step, np.frombuffer(b, np.uint8).reshape(hh, w, 3); n += 1

def faces(img):
    import mediapipe as mp
    r = _landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    out = []
    for i, lm in enumerate(r.face_landmarks):
        P = np.array([(q.x, q.y) for q in lm]); P[:, 0] *= img.shape[1]; P[:, 1] *= img.shape[0]
        jaw = next((b.score for b in r.face_blendshapes[i] if b.category_name == "jawOpen"), 0.0) if r.face_blendshapes else 0.0
        fh = np.linalg.norm(P[10] - P[152])
        gap = max(0.0, P[14][1] - P[13][1]) / fh if fh > 1 else 0.0
        out.append(dict(gap=float(gap), jaw=float(jaw), fh=float(fh), cx=float(P[:, 0].mean()), cy=float(P[:, 1].mean())))
    return out

def measure(path, upto=0.85):
    """largest face per frame. Opening stats on the talking part only (first `upto` of the clip: generated takes often freeze at the
    end); jaw = MediaPipe 'jawOpen' blendshape (pose-robust: the lip gap / face height ratio overstates a 3/4 face looking up);
    sync = best correlation of the lip gap with the voice loudness over lags of -6..6 frames (all frames)."""
    g, j = [], []
    for k, img in frames(path, step=1):
        fs = faces(img)
        f = max(fs, key=lambda f: f["fh"]) if fs else None
        g.append(f["gap"] if f else np.nan); j.append(f["jaw"] if f else np.nan)
    G = np.array(g); J = np.array(j); n = max(1, int(len(G) * upto))
    talk = G[:n][~np.isnan(G[:n])]; jt = J[:n][~np.isnan(J[:n])]
    if not len(talk): return dict(p50=None, p90=None, p98=None, max=None, jaw98=None, frames=0, sync=0.0, lag=0)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32); hop = 16000 // 24
    e = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2)) if (i + 1) * hop <= len(x) else 0.0 for i in range(len(G))])
    g0 = np.nan_to_num(G)
    sync, lag = max(((float(np.corrcoef(np.roll(g0, l), e)[0, 1]) if g0.std() > 0 and e.std() > 0 else 0.0, l) for l in range(-6, 7)))
    return dict(p50=float(np.percentile(talk, 50)), p90=float(np.percentile(talk, 90)), p98=float(np.percentile(talk, 98)),
                max=float(talk.max()), jaw98=float(np.percentile(jt, 98)), frames=int(len(talk)), sync=sync, lag=lag)

JAW_LIMIT = float(os.environ.get("MOUTH_JAW_LIMIT", "0.20"))
GAP_CAP = float(os.environ.get("MOUTH_GAP_CAP", "0.16"))
MIN_P90 = float(os.environ.get("MOUTH_MIN_P90", "0.012"))     # below this the lips do not visibly speak
MIN_SYNC = float(os.environ.get("MOUTH_MIN_SYNC", "0.18"))    # lip gap vs voice loudness
def passes(path, limit=None, silent=False):
    m = measure(path)
    if m["p98"] is None: return False, m
    # wide only when both measures agree (each alone is fooled by pose: lip gap by a 3/4 face looking up, jawOpen by a head
    # tilted down), or when one is far out
    m["wide"] = bool((m["jaw98"] > JAW_LIMIT and m["p98"] > LIMIT) or m["p98"] > GAP_CAP or m["jaw98"] > 0.40)
    ok = (not m["wide"]) and (silent or (m["p90"] >= MIN_P90 and m["sync"] >= MIN_SYNC))
    return ok, m

def calibrate(path):
    """reference video: every face that is big enough, pooled"""
    g = []
    for k, img in frames(path, step=3, w=1080):
        for f in faces(img):
            if f["fh"] > 60: g.append(f["gap"])
    g = np.array(g)
    print(f"{os.path.basename(path)}: {len(g)} face samples  p50={np.percentile(g,50):.3f} p90={np.percentile(g,90):.3f} "
          f"p95={np.percentile(g,95):.3f} p98={np.percentile(g,98):.3f} p99={np.percentile(g,99):.3f} max={g.max():.3f}")
    return g

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--ref":
        for p in a[1:]: calibrate(p)
    else:
        failed = False
        for p in a:
            ok, m = passes(p)
            failed |= not ok
            fmt = lambda v: "  -  " if v is None else f"{v:.3f}"
            print(f"{'PASS' if ok else 'FAIL'} p50={fmt(m['p50'])} p90={fmt(m['p90'])} p98={fmt(m['p98'])} max={fmt(m['max'])} jaw98={fmt(m['jaw98'])} sync={m['sync']:.2f}@{m['lag']} n={m['frames']}  {p}", flush=True)
        sys.exit(1 if failed else 0)
