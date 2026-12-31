"""Scoreboard reading, written summaries and highlight reels (no Streamlit imports)."""
from __future__ import annotations

import os
import time
import re
import subprocess

import matchlens_core as mc

_SCORE = re.compile(r"(?<![\d.])(\d{1,3})\s*[/\-]\s*(10|\d)(?![\d.])")
_OVERS = re.compile(r"(?<![\d.])(\d{1,3})\.([0-6])(?![\d.])")
_BATTER = re.compile(r"(?<![\d.])(\d{1,3})\*?\s*\((\d{1,3})\)")


def parse_scoreboard(text: str):
    """Return {'runs','wickets','balls','batters'} or None. Expects runs/wickets order."""
    m = _SCORE.search(text)
    if not m:
        return None
    o = _OVERS.search(text)
    return {"runs": int(m[1]), "wickets": int(m[2]),
            "balls": int(o[1]) * 6 + int(o[2]) if o else None,
            "batters": tuple(int(b[0]) for b in _BATTER.findall(text))}


def crop(frame, box):
    """box = (left, top, right, bottom) as fractions of the frame."""
    h, w = frame.shape[:2]
    return frame[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]


def preview_frame(video_path: str):
    import cv2
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // 2))
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def read_scoreboard(video_path: str, box, every: float = 2.0, progress_cb=None, parse=None, max_seconds: float = 150):
    """OCR the cropped score graphic about once every `every` seconds."""
    import cv2
    from rapidocr import RapidOCR
    engine = RapidOCR()
    started, last_img, parsed = time.monotonic(), None, None
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1
    step = max(int(round(fps * every)), 1)
    readings, i = [], 0
    while time.monotonic() - started < max_seconds and cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                img = crop(frame, box)
                if img.shape[0] < 120:  # small text reads better enlarged
                    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                # OCR is slow, so reuse the last reading while the graphic looks the same
                if last_img is None or (cv2.absdiff(img, last_img) > 50).mean() > 0.001:
                    result = engine(img)
                    parsed = (parse or parse_scoreboard)(" ".join(result.txts or ()))
                    last_img = img
                if parsed:
                    readings.append({"time": i / fps, **parsed})
            if progress_cb:
                progress_cb(min(i / total, 1.0))
        i += 1
    cap.release()
    return readings


def stable_states(readings, need: int = 2):
    """Keep a score only once it is read `need` times in a row."""
    states, run = [], []
    for r in readings:
        if run and (r["runs"], r["wickets"], r["batters"]) != (run[0]["runs"], run[0]["wickets"], run[0]["batters"]):
            run = []
        run.append(r)
        if len(run) == need:
            states.append(run[0])
    return states


def score_events(states):
    events = []

    def add(state, label, old):
        events.append({"time": state["time"], "event": label, "confidence": 0.9,
                       "source": "scoreboard", "crowd_z": None,
                       "commentary": f"Score changed from {old['runs']}/{old['wickets']} "
                                     f"to {state['runs']}/{state['wickets']}."})

    for a, b in zip(states, states[1:]):
        dr, dw = b["runs"] - a["runs"], b["wickets"] - a["wickets"]
        # big jumps mean a new innings, a long break or a misread
        if not (0 <= dr <= 7 and 0 <= dw <= 1):
            continue
        one_ball = a["balls"] is None or b["balls"] is None or 0 <= b["balls"] - a["balls"] <= 1
        if dw == 1:
            add(b, "Wicket", a)
        elif one_ball and dr in (4, 6):
            add(b, "Four" if dr == 4 else "Six", a)
        for mark, label in ((50, "Fifty"), (100, "Century")):
            if any(p < mark <= n and n - p <= 7 for p, n in zip(a["batters"], b["batters"])):
                add(b, label, a)
    return events


def merge_scoreboard(events, score_evs, states, lag: float = 12.0):
    """Confirm audio events with score changes, add missed ones, flag unsupported ones."""
    out = [dict(e) for e in events]
    used = set()
    for s in score_evs:
        near = [i for i, e in enumerate(out) if i not in used and -3 <= s["time"] - e["time"] <= lag
                and e["event"] in (s["event"], mc.CROWD_LABEL)]
        if near:
            i = min(near, key=lambda i: (out[i]["event"] != s["event"], abs(s["time"] - out[i]["time"])))
            e = out[i]
            used.add(i)
            if e["event"] == mc.CROWD_LABEL:
                e["event"] = s["event"]
            e.update(source="confirmed by scoreboard", confidence=0.99)
        else:
            used.add(len(out))
            out.append({**s, "time": max(s["time"] - 4, 0)})
    for i, e in enumerate(out):
        if i in used or e["event"] not in ("Six", "Four", "Wicket"):
            continue
        covered = (any(x["time"] <= e["time"] for x in states)
                   and any(x["time"] >= e["time"] + lag for x in states))
        if covered:
            e.update(source="not on scoreboard", confidence=round(max(e["confidence"] - 0.3, 0.4), 2))
    return sorted(out, key=lambda e: e["time"])


_WORDS = {"Six": ("six", "sixes"), "Four": ("four", "fours"), "Wicket": ("wicket", "wickets"),
          "Fifty": ("fifty", "fifties"), "Century": ("century", "centuries")}
_PHRASE = {"Six": "a six was hit", "Four": "a four was hit", "Wicket": "a wicket fell",
           "Fifty": "a batter reached fifty", "Century": "a batter reached a century",
           mc.CROWD_LABEL: "the crowd reacted loudly"}


def _join(bits):
    return bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + " and " + bits[-1]


def write_summary(events, duration, states=(), detailed=False):
    if not events and not states:
        return "No key moments were detected in this clip."
    counts = {k: sum(e["event"] == k for e in events) for k in _WORDS}
    bits = [f"{n} {_WORDS[k][n != 1]}" for k, n in counts.items() if n]
    text = [f"This {mc.stamp(duration)} clip features {_join(bits)}." if bits
            else f"No boundaries, wickets or milestones were identified in this {mc.stamp(duration)} clip."]
    if states:
        a, b = states[0], states[-1]
        text.append(f"The scoreboard read {a['runs']}/{a['wickets']} at the first reading "
                    f"and {b['runs']}/{b['wickets']} at the last.")
    if not detailed:
        key = [e for e in events if e["event"] in ("Wicket", "Six", "Century")]
        if key:
            best = max(key, key=lambda e: e["confidence"])
            text.append(f"A highlight came at {mc.stamp(best['time'])}, when {_PHRASE[best['event']]}.")
        return " ".join(text)
    lines = [f"At {mc.stamp(e['time'])}, {_PHRASE[e['event']]}." for e in events]
    return " ".join(text) + "\n\n" + " ".join(lines)


def clip_ranges(events, duration, before=6.0, after=5.0):
    ranges = []
    for e in sorted(events, key=lambda e: e["time"]):
        a, b = max(e["time"] - before, 0), min(e["time"] + after, duration)
        if ranges and a <= ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], b)
        elif b > a:
            ranges.append([a, b])
    return ranges


def make_reel(ffmpeg, video_path, ranges, workdir):
    """Cut each range, join them and return the MP4 path."""
    if not ranges:
        raise ValueError("There are no moments to put in the reel.")

    def run(args):
        p = subprocess.run([ffmpeg, "-y", *args], capture_output=True, text=True, errors="replace")
        if p.returncode:
            raise RuntimeError("Could not build the reel: " + p.stderr[-400:])

    names = []
    for i, (a, b) in enumerate(ranges):
        names.append(f"clip{i:03d}.mp4")
        run(["-ss", f"{a:.2f}", "-i", video_path, "-t", f"{b - a:.2f}",
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", os.path.join(workdir, names[-1])])
    listing, out = os.path.join(workdir, "list.txt"), os.path.join(workdir, "highlights.mp4")
    with open(listing, "w") as f:
        f.writelines(f"file '{n}'\n" for n in names)
    run(["-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", out])
    return out
