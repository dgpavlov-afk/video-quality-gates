"""Compares mouth movement with the voice in one shot.

The mouth is the inner-lip gap divided by face height (MediaPipe) on every frame. The voice is an energy-based
speech detector on the shot's own audio track.

Speaking shot: fails when the mouth moves outside the speech (lips_before_voice, lips_in_pause, lips_after_voice),
when there is speech over a still mouth (voice_without_lips), or when the mouth starts too early or late (onset_offset).
Silent shot: fails when the mouth moves at all for longer than MOVE_MAX seconds (silent_lips).

  python lipsync_gate.py clip.mp4 START END voice.wav
  python lipsync_gate.py clip.mp4 START END silent

The clip must be 24 fps. Exit code: 0 pass, 1 fail, 2 no face to judge.
"""
import os, sys, json, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mouthcheck
FPS = 24
MOVE_MAX = float(os.environ.get("LIP_MOVE_MAX", "0.15"))
CLOSED_MAX = float(os.environ.get("LIP_CLOSED_MAX", "0.30"))
ONSET_MAX = float(os.environ.get("LIP_ONSET_MAX", "0.12"))
PAD = 0.10                         # a word's mouth shape starts/ends a little around the ASR word times
_cache = {}
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".lipsync_cache.json")
try: _disk = json.load(open(CACHE_FILE))
except Exception: _disk = {}

def gaps(video):
    """lip gap per frame of the whole clip (NaN where no face); cached by path, size and modification time"""
    k = f"{os.path.abspath(video)}|{os.path.getsize(video)}|{os.path.getmtime(video)}"
    if k in _cache: return _cache[k]
    if k in _disk: _cache[k] = np.array(_disk[k], float); return _cache[k]
    g = []
    for _, img in mouthcheck.frames(video, step=1, w=576):
        fs = mouthcheck.faces(img); f = max(fs, key=lambda f: f["fh"]) if fs else None
        g.append(f["gap"] if f else np.nan)
    G = np.array(g, float); _cache[k] = G; _disk[k] = [None if np.isnan(x) else round(float(x), 5) for x in G]
    try: json.dump(_disk, open(CACHE_FILE, "w"))
    except Exception: pass
    return G

def vad(audio, n):
    """speech per video frame from the shot's own voice track (energy based: speech recognition often puts the
    first word at 0.0 s although the voice starts later)"""
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", audio, "-ac", "1", "-ar", "16000", "-af", "highpass=f=120,lowpass=f=4000",
                                      "-f", "f32le", "-"], capture_output=True).stdout, np.float32)
    hop = 16000 // FPS; m = min(n, len(x) // hop)
    db = np.full(n, -120.0); db[:m] = [20 * np.log10(np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2)) + 1e-6) for i in range(m)]
    sp = db > max(db.max() - 28, np.percentile(db[:m], 20) + 8 if m else -60)
    k = 4                                                        # close gaps shorter than 4 frames (inside words)
    for i in range(len(sp)):
        if not sp[i] and sp[max(0, i - 1)] and sp[min(len(sp) - 1, i + 1):min(len(sp), i + k)].any(): sp[i] = True
    return sp

def smooth(G):
    g = np.nan_to_num(G, nan=np.nanmedian(G) if np.isfinite(G).any() else 0.0)
    sm = np.convolve(g, np.ones(3) / 3, mode="same"); return sm, float(np.percentile(sm, 10)), np.abs(np.gradient(sm))

def runs(mask, a_frame):
    out, s = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and s is None: s = i
        if not v and s is not None: out.append((a_frame + s, a_frame + i)); s = None
    return out

def check(video, a, b, audio=None):
    """audio=None: silent shot (nobody in it may talk). audio=path: the voice track of this shot (same timing as video)."""
    G = gaps(video); f0, f1 = max(0, int(round(a * FPS))), min(len(G), int(round(b * FPS)))
    if f1 - f0 < 3: return dict(ok=True, issues=[], onset=None)
    if np.isnan(G[f0:f1]).mean() > 0.5: return dict(ok=True, issues=[], onset=None, note="no face")
    sm, base, vel = smooth(G); issues = []
    if audio is None:
        mv = (sm > base + 0.015) | (vel > 0.004)
        for s_, e_ in runs(mv[f0:f1], f0):
            if (e_ - s_) / FPS > MOVE_MAX: issues.append((s_ / FPS, e_ / FPS, "silent_lips", f"mouth moves {(e_ - s_) / FPS:.2f}s with no voice"))
        return dict(ok=not issues, issues=issues, onset=None)
    sp = vad(audio, len(G))
    if not sp.any(): return dict(ok=False, issues=[(a, b, "no_voice", "no speech found in the voice track")], onset=None)
    o = sm[sp] - base                                            # thresholds adapt to how much THIS take moves when it talks
    o_thr = base + max(0.006, 0.35 * float(np.percentile(o, 75))); v_thr = max(0.0015, 0.5 * float(np.median(vel[sp])))
    mv = (sm > o_thr) | (vel > v_thr)
    pad = int(PAD * FPS); spd = sp.copy()
    for i in np.where(sp)[0]: spd[max(0, i - pad):i + pad + 1] = True
    first, last = int(np.argmax(sp)), len(sp) - 1 - int(np.argmax(sp[::-1]))
    for s_, e_ in runs(mv[f0:f1] & ~spd[f0:f1], f0):
        if (e_ - s_) / FPS > MOVE_MAX:
            kind = "lips_before_voice" if e_ <= first + 1 else ("lips_after_voice" if s_ >= last - 1 else "lips_in_pause")
            issues.append((s_ / FPS, e_ / FPS, kind, f"mouth moves {(e_ - s_) / FPS:.2f}s without voice"))
    for s_, e_ in runs(sp[f0:f1] & ~mv[f0:f1], f0):
        if (e_ - s_) / FPS > CLOSED_MAX: issues.append((s_ / FPS, e_ / FPS, "voice_without_lips", f"voice for {(e_ - s_) / FPS:.2f}s, mouth still"))
    onset = next((i for i in range(max(0, first - 15), min(len(mv) - 2, first + 15)) if mv[i:i + 3].all()), None)
    if onset is not None and abs(onset - first) / FPS > ONSET_MAX and f0 <= min(onset, first) < f1:
        issues.append((min(onset, first) / FPS, max(onset, first) / FPS, "onset_offset", f"mouth starts {(onset - first) / FPS:+.2f}s vs the voice"))
    return dict(ok=not issues, issues=issues, onset=None if onset is None else onset / FPS, voice_on=first / FPS, voice_off=(last + 1) / FPS)

if __name__ == "__main__":
    v, a, b = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    au = None if len(sys.argv) < 5 or sys.argv[4] == "silent" else sys.argv[4]
    r = check(v, a, b, au); print(json.dumps(r, indent=1))
    sys.exit(2 if r.get("note") == "no face" else 0 if r["ok"] else 1)
