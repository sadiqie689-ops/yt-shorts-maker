#!/usr/bin/env python3
"""
YouTube / podcast  ->  Shorts (9:16) otomatis.

Alur:
  1. Download video (yt-dlp)            -> work/source.mp4
  2. Transkrip + timestamp per kata      -> work/transcript.json (faster-whisper)
  3. Pilih momen terbaik                 -> AI (Claude / Gemini) atau heuristik, atau timestamp manual
  4. Potong, crop vertikal ikut wajah, subtitle karaoke  -> output/short_XX.mp4
  5. Tulis output/clips.json + output/summary.md

Contoh lokal:
  python scripts/make_shorts.py --url "https://youtu.be/xxxx" --num-clips 3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT_W, OUT_H = 1080, 1920

HOOK_WORDS = [
    # Indonesia
    "rahasia", "ternyata", "jangan", "kenapa", "gimana", "bagaimana", "penting", "gila", "serius",
    "masalahnya", "sebenarnya", "sebenernya", "faktanya", "kesalahan", "salah", "pertama", "intinya",
    "cara", "tips", "bahaya", "nggak nyangka", "gak nyangka", "jujur", "uang", "duit", "sukses", "gagal",
    # English
    "secret", "never", "why", "how", "mistake", "truth", "actually", "crazy", "important", "money",
    "nobody", "everyone", "biggest", "worst", "best", "honestly",
]


# --------------------------------------------------------------------------- utils
def log(*a):
    print(*a, flush=True)


def run(cmd: list[str], **kw):
    log("$", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    j = json.loads(out)
    st = j["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    return {"w": int(st["width"]), "h": int(st["height"]),
            "fps": float(num) / float(den or 1), "duration": float(j["format"]["duration"])}


def fmt_ts(sec: float) -> str:
    sec = max(0, sec)
    h, m, s = int(sec // 3600), int(sec % 3600 // 60), sec % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}" if h else f"{m:02d}:{s:05.2f}"


def parse_ts(s: str) -> float:
    parts = [float(p) for p in s.strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


# --------------------------------------------------------------------------- 1. download
def download(url: str, work: Path, cookies: str | None) -> tuple[Path, str]:
    p = Path(url)
    if p.exists():  # file lokal (untuk testing)
        dst = work / "source.mp4"
        shutil.copy(p, dst)
        return dst, p.stem

    cmd = ["yt-dlp", "--no-playlist", "--write-info-json",
           "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
           "--merge-output-format", "mp4", "-o", str(work / "source.%(ext)s")]
    if cookies and Path(cookies).exists():
        cmd += ["--cookies", cookies]
    cmd.append(url)
    run(cmd)
    src = work / "source.mp4"
    if not src.exists():
        cands = sorted(work.glob("source.*"), key=lambda f: f.stat().st_size, reverse=True)
        cands = [c for c in cands if c.suffix not in (".json",)]
        src = cands[0]
    title = "video"
    info = work / "source.info.json"
    if info.exists():
        title = json.loads(info.read_text()).get("title", title)
    return src, title


# --------------------------------------------------------------------------- 2. transcribe
def transcribe(video: Path, work: Path, model_size: str, language: str) -> dict:
    cache = work / "transcript.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from faster_whisper import WhisperModel  # import di sini supaya mode test tidak butuh

    import numpy as np

    # Audio di-decode oleh ffmpeg lalu dikirim sebagai array, supaya tidak bergantung
    # pada PyAV (versi PyAV baru tidak cocok dengan decoder bawaan faster-whisper).
    pcm = work / "audio_16k.pcm"
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000",
         "-f", "s16le", "-acodec", "pcm_s16le", pcm])
    audio = np.fromfile(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    log(f"Transkrip dengan whisper '{model_size}' (CPU)… ini bagian paling lama.")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        audio, language=None if language in ("", "auto") else language,
        word_timestamps=True, vad_filter=True, beam_size=1)
    segs, words = [], []
    for s in segments:
        segs.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()})
        for w in (s.words or []):
            words.append({"start": round(w.start, 2), "end": round(w.end, 2), "word": w.word.strip()})
        log(f"  [{fmt_ts(s.start)}] {s.text.strip()[:90]}")
    data = {"language": info.language, "segments": segs, "words": words}
    cache.write_text(json.dumps(data, ensure_ascii=False))
    return data


# --------------------------------------------------------------------------- 3. pilih highlight
def _http_json(url: str, body: dict, headers: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        err = RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='ignore')[:500]}")
        err.code = e.code
        raise err from e


RETRY_CODES = {429, 500, 502, 503, 504, 529}


def _with_retry(label: str, fn, waits=(10, 30, 60)):
    """Coba ulang saat server AI sibuk (429/5xx)."""
    for i in range(len(waits) + 1):
        try:
            return fn()
        except RuntimeError as e:
            code = getattr(e, "code", None)
            if code not in RETRY_CODES or i == len(waits):
                raise
            log(f"  {label} sibuk (HTTP {code}), coba lagi dalam {waits[i]} detik…")
            time.sleep(waits[i])


def ask_llm(prompt: str) -> str | None:
    errors = []
    if os.getenv("ANTHROPIC_API_KEY"):
        model = os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-5-5"
        log(f"Memilih highlight dengan Claude ({model})…")
        try:
            r = _with_retry("Claude", lambda: _http_json(
                "https://api.anthropic.com/v1/messages",
                {"model": model, "max_tokens": 4000, "messages": [{"role": "user", "content": prompt}]},
                {"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                 "anthropic-version": "2023-06-01", "content-type": "application/json"}))
            return "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        except Exception as e:
            log(f"!! Claude gagal: {str(e)[:200]}")
            errors.append(e)
    if os.getenv("GEMINI_API_KEY"):
        # model utama + cadangan, dipakai berurutan kalau model sebelumnya sibuk/tidak ada
        models = [os.getenv("GEMINI_MODEL") or "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"]
        for model in dict.fromkeys(models):
            log(f"Memilih highlight dengan Gemini ({model})…")
            try:
                r = _with_retry(f"Gemini {model}", lambda: _http_json(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    {"contents": [{"parts": [{"text": prompt}]}],
                     "generationConfig": {"temperature": 0.4, "responseMimeType": "application/json"}},
                    {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "content-type": "application/json"}),
                    waits=(10, 30))
                return r["candidates"][0]["content"]["parts"][0]["text"]
            except Exception as e:
                log(f"!! Gemini {model} gagal: {str(e)[:200]}")
                errors.append(e)
    if errors:
        raise errors[-1]
    return None


def pick_with_llm(tr: dict, n: int, min_s: float, max_s: float) -> list[dict] | None:
    lines = [f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in tr["segments"]]
    text = "\n".join(lines)
    if len(text) > 350_000:  # potong transkrip yang sangat panjang
        text = text[:350_000]
    prompt = f"""Kamu editor video short-form (TikTok/Reels/Shorts) yang jago memilih momen viral.
Di bawah ini transkrip video dengan timestamp detik [mulai-selesai].

Pilih {n} klip TERBAIK untuk dijadikan short. Aturan:
- Durasi tiap klip {min_s:.0f}-{max_s:.0f} detik.
- Klip harus bisa berdiri sendiri (penonton paham tanpa konteks lain).
- 3 detik pertama harus punya hook kuat (pertanyaan, pernyataan mengejutkan, opini tegas, cerita).
- Mulai di awal kalimat dan selesai di akhir kalimat/poin. Klip tidak boleh tumpang tindih.
- Judul singkat dan menarik (maks 8 kata) dalam bahasa yang sama dengan transkrip.

Balas HANYA JSON array, tanpa teks lain:
[{{"start": 123.4, "end": 170.2, "title": "...", "reason": "kenapa menarik", "score": 1-100}}]

TRANSKRIP:
{text}"""
    try:
        raw = ask_llm(prompt)
    except Exception as e:  # jangan gagalkan seluruh job, jatuh ke heuristik
        log(f"!! LLM gagal: {e}")
        return None
    if not raw:
        return None
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        log("!! Jawaban LLM bukan JSON array, pakai heuristik.")
        return None
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        log("!! JSON dari LLM rusak, pakai heuristik.")
        return None
    clips = []
    for it in items:
        try:
            clips.append({"start": float(it["start"]), "end": float(it["end"]),
                          "title": str(it.get("title", "")).strip(),
                          "reason": str(it.get("reason", "")).strip(),
                          "score": float(it.get("score", 0) or 0)})
        except (KeyError, TypeError, ValueError):
            continue
    return clips or None


def loudness_curve(video: Path, work: Path) -> list[float]:
    """RMS per detik (0..1) untuk heuristik."""
    try:
        import numpy as np
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "8000",
                              "-f", "s16le", "-"], check=True, capture_output=True).stdout
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        secs = len(a) // 8000
        if secs == 0:
            return []
        rms = np.sqrt((a[: secs * 8000].reshape(secs, 8000) ** 2).mean(axis=1))
        mx = float(rms.max()) or 1.0
        return (rms / mx).tolist()
    except Exception as e:
        log(f"(loudness dilewati: {e})")
        return []


def pick_heuristic(tr: dict, n: int, min_s: float, max_s: float, loud: list[float]) -> list[dict]:
    log("Memilih highlight dengan heuristik (tanpa AI)…")
    segs = tr["segments"]
    cands = []
    for i in range(len(segs)):
        j = i
        while j < len(segs) and segs[j]["end"] - segs[i]["start"] < min_s:
            j += 1
        while j < len(segs) and segs[j]["end"] - segs[i]["start"] <= max_s:
            st, en = segs[i]["start"], segs[j]["end"]
            txt = " ".join(s["text"] for s in segs[i:j + 1])
            low = txt.lower()
            dur = en - st
            wps = len(txt.split()) / dur
            hook_txt = segs[i]["text"].lower()
            score = 0.0
            score += min(wps, 4.0) * 2.0                                   # bicara padat
            score += 3.0 * sum(low.count(w) for w in HOOK_WORDS) / max(1, dur / 10)
            score += 4.0 * sum(hook_txt.count(w) for w in HOOK_WORDS)      # hook di kalimat pertama
            score += 2.0 * ("?" in hook_txt)
            score += 1.0 * (low.count("!") + low.count("?"))
            if loud:
                a, b = int(st), max(int(st) + 1, int(en))
                seg_l = loud[a:b]
                if seg_l:
                    score += 6.0 * (sum(seg_l) / len(seg_l))
            if txt.strip().endswith((".", "!", "?")):
                score += 2.0
            first = segs[i]["text"].split()
            title = " ".join(first[:7]) + ("…" if len(first) > 7 else "")
            cands.append({"start": st, "end": en, "title": title, "reason": "heuristik", "score": score})
            j += 1
    cands.sort(key=lambda c: c["score"], reverse=True)
    chosen: list[dict] = []
    for c in cands:
        if all(c["end"] <= o["start"] or c["start"] >= o["end"] for o in chosen):
            chosen.append(c)
        if len(chosen) >= n:
            break
    return chosen


def parse_manual(spec: str, words: list[dict]) -> list[dict]:
    clips = []
    for k, part in enumerate(re.split(r"[,\n;]+", spec)):
        part = part.strip()
        if not part:
            continue
        a, b = re.split(r"\s*-\s*", part, maxsplit=1)
        clips.append({"start": parse_ts(a), "end": parse_ts(b), "title": "",
                      "reason": "manual", "score": 0})
    return clips


def snap(clips: list[dict], tr: dict, duration: float, min_s: float, max_s: float, strict: bool) -> list[dict]:
    """Rapikan batas klip ke awal/akhir kalimat & batasi durasi."""
    segs = tr["segments"]
    out = []
    for c in clips:
        st, en = max(0.0, c["start"]), min(duration, c["end"])
        if segs:
            starts = [s["start"] for s in segs]
            ends = [s["end"] for s in segs]
            near_st = min(starts, key=lambda x: abs(x - st))
            near_en = min(ends, key=lambda x: abs(x - en))
            if abs(near_st - st) < 2.5:
                st = near_st
            if abs(near_en - en) < 2.5 and near_en > st:
                en = near_en
        if strict:
            if en - st > max_s:
                en = st + max_s
            if en - st < min_s:
                en = min(duration, st + min_s)
        st = max(0.0, st - 0.15)
        en = min(duration, en + 0.35)
        if en - st >= 3:
            out.append({**c, "start": round(st, 2), "end": round(en, 2)})
    return out


# --------------------------------------------------------------------------- 4a. subtitle ASS
def ass_escape(t: str) -> str:
    return t.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def ass_time(t: float) -> str:
    t = max(0.0, t)
    h, m = int(t // 3600), int(t % 3600 // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def build_ass(words: list[dict], clip: dict, path: Path, title_overlay: bool, uppercase: bool,
              font: str, max_words: int = 3):
    st, en = clip["start"], clip["end"]
    ws = [w for w in words if w["end"] > st and w["start"] < en and w["word"]]
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{font},88,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,7,3,2,60,60,560,1
Style: Hook,{font},70,&H00FFFFFF,&H00FFFFFF,&H00000000,&HB4000000,-1,0,0,0,100,100,0,0,3,18,0,8,80,80,230,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    if title_overlay and clip.get("title"):
        t = ass_escape(clip["title"])
        lines.append(f"Dialogue: 1,{ass_time(0)},{ass_time(min(3.5, en - st))},Hook,,0,0,0,,"
                     f"{{\\fad(150,250)}}{t}")

    # kelompokkan kata jadi potongan pendek
    chunks, cur = [], []
    for w in ws:
        if cur and (len(cur) >= max_words or w["start"] - cur[-1]["end"] > 0.6
                    or cur[-1]["word"].endswith((".", "?", "!", ","))):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)

    for ch in chunks:
        texts = [ass_escape(w["word"].upper() if uppercase else w["word"]) for w in ch]
        for i, w in enumerate(ch):
            a = max(w["start"], st) - st
            b = (ch[i + 1]["start"] if i + 1 < len(ch) else w["end"]) - st
            b = min(b, en - st)
            if b <= a:
                continue
            parts = []
            for k, tx in enumerate(texts):
                if k == i:
                    parts.append(f"{{\\c&H00E6FF&\\fscx108\\fscy108}}{tx}{{\\c&HFFFFFF&\\fscx100\\fscy100}}")
                else:
                    parts.append(tx)
            lines.append(f"Dialogue: 0,{ass_time(a)},{ass_time(b)},Sub,,0,0,0,,{' '.join(parts)}")
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- 4b. crop & render
def cut_raw(src: Path, clip: dict, dst: Path):
    """Potong akurat (re-encode) supaya frame & audio sinkron."""
    run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{clip['start']:.3f}", "-i", src,
         "-t", f"{clip['end'] - clip['start']:.3f}", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "16", "-c:a", "aac", "-b:a", "192k", "-avoid_negative_ts", "make_zero", dst])


def face_centers(raw: Path, info: dict, sample_fps: float = 5.0) -> list[tuple[float, float]]:
    """Kembalikan [(t, x_center_px)] dari wajah yang terdeteksi."""
    import cv2
    scale = 480.0 / info["h"] if info["h"] > 480 else 1.0
    sw, sh = int(info["w"] * scale), int(info["h"] * scale)

    # Detektor utama: YuNet (akurat, ikut di repo: models/face_detection_yunet.onnx)
    detect = None
    model = Path(os.getenv("FACE_MODEL") or Path(__file__).resolve().parent.parent / "models" /
                 "face_detection_yunet.onnx")
    if model.exists() and hasattr(cv2, "FaceDetectorYN"):
        try:
            yn = cv2.FaceDetectorYN.create(str(model), "", (sw, sh), 0.6)
            detect = lambda img: [] if (r := yn.detect(img)[1]) is None else [tuple(f[:4]) for f in r]
        except Exception as e:
            log(f"  (YuNet gagal dimuat: {e})")
    if detect is None:  # cadangan: Haar cascade
        xml = os.path.join(getattr(getattr(cv2, "data", None), "haarcascades", ""),
                           "haarcascade_frontalface_default.xml")
        cascade = cv2.CascadeClassifier(xml)
        if cascade.empty():
            log("  !! Tidak ada detektor wajah, pakai crop tengah.")
            return []
        detect = lambda img: list(cascade.detectMultiScale(
            cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), 1.15, 5, minSize=(30, 30)))

    cap = cv2.VideoCapture(str(raw))
    fps = cap.get(cv2.CAP_PROP_FPS) or info["fps"]
    step = max(1, int(round(fps / sample_fps)))
    pts, idx, prev_x = [], 0, None
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            small = cv2.resize(frame, (sw, sh)) if scale != 1.0 else frame
            faces = detect(small)
            if len(faces):
                # pilih wajah besar, tapi lebih suka yang dekat posisi sebelumnya (anti lompat-lompat)
                best, best_s = None, -1e9
                for (x, y, w, h) in faces:
                    cx = (x + w / 2) / scale
                    s = w * h
                    if prev_x is not None:
                        s -= 0.15 * (w * h) * abs(cx - prev_x) / (info["w"] * 0.1)
                    if s > best_s:
                        best, best_s = cx, s
                prev_x = best
                pts.append((idx / fps, best))
        idx += 1
    cap.release()
    return pts


def camera_path(pts, n_frames: int, fps: float, src_w: int, crop_w: int) -> list[int]:
    """Gerakan kamera halus dengan dead-zone."""
    center = src_w / 2
    if not pts:
        return [int(center - crop_w / 2)] * n_frames
    ts = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    # median filter 5 sampel buat buang deteksi palsu
    med = []
    for i in range(len(xs)):
        win = sorted(xs[max(0, i - 2): i + 3])
        med.append(win[len(win) // 2])
    import bisect
    cam = med[0]
    target = med[0]
    dead = crop_w * 0.18
    out = []
    for f in range(n_frames):
        t = f / fps
        k = bisect.bisect_left(ts, t)
        k = min(max(k, 0), len(ts) - 1)
        obs = med[k]
        if abs(obs - target) > dead:
            target = obs
        cam += (target - cam) * 0.12
        x = int(round(cam - crop_w / 2))
        out.append(min(max(0, x), src_w - crop_w))
    return out


def render_clip(src: Path, clip: dict, idx: int, work: Path, out: Path, words: list[dict],
                crop_mode: str, subtitles: bool, title_overlay: bool, uppercase: bool, font: str) -> Path:
    raw = work / f"raw_{idx:02d}.mp4"
    cut_raw(src, clip, raw)
    info = probe(raw)
    ass = work / f"sub_{idx:02d}.ass"
    use_ass = subtitles or title_overlay
    if use_ass:
        build_ass(words if subtitles else [], clip, ass, title_overlay, uppercase, font)
    dst = out / f"short_{idx:02d}.mp4"
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart"]
    ass_f = f",ass={ass.name}" if use_ass else ""
    W, H = info["w"], info["h"]
    is_vertical = W / H <= 9 / 16 + 0.01

    if crop_mode == "blur" or is_vertical:
        vf = (f"[0:v]split[a][b];[a]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
              f"crop={OUT_W}:{OUT_H},boxblur=25:3,eq=brightness=-0.08[bg];"
              f"[b]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1{ass_f}[v]")
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw.name, "-filter_complex", vf,
             "-map", "[v]", "-map", "0:a?", *enc, dst.resolve()], cwd=work)
        return dst

    crop_w = int(H * 9 / 16) // 2 * 2
    if crop_mode == "center":
        vf = f"crop={crop_w}:{H}:(iw-{crop_w})/2:0,scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1{ass_f}"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw.name, "-vf", vf, *enc, dst.resolve()], cwd=work)
        return dst

    # crop_mode == "face": OpenCV baca frame -> crop -> pipe ke ffmpeg
    import cv2
    log(f"  deteksi wajah klip {idx}…")
    pts = face_centers(raw, info)
    n_frames = int(round(info["duration"] * info["fps"])) + 5
    xs = camera_path(pts, n_frames, info["fps"], W, crop_w)
    log(f"  {len(pts)} titik wajah, render…")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{info['fps']:.5f}",
         "-i", "-", "-i", raw.name, "-map", "0:v", "-map", "1:a?",
         "-vf", f"setsar=1{ass_f}", *enc, "-shortest", str(dst.resolve())],
        stdin=subprocess.PIPE, cwd=work)
    cap = cv2.VideoCapture(str(raw))
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        x = xs[min(f, len(xs) - 1)]
        crop = frame[:, x:x + crop_w]
        crop = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
        ff.stdin.write(crop.tobytes())
        f += 1
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg render gagal")
    return dst


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="Link YouTube / video, atau path file lokal")
    ap.add_argument("--num-clips", type=int, default=3)
    ap.add_argument("--min-sec", type=float, default=25)
    ap.add_argument("--max-sec", type=float, default=60)
    ap.add_argument("--crop", choices=["face", "center", "blur"], default="face")
    ap.add_argument("--subtitles", default="true")
    ap.add_argument("--title-overlay", default="true")
    ap.add_argument("--uppercase", default="true")
    ap.add_argument("--language", default="auto")
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--timestamps", default="", help="Manual: '01:20-02:05, 10:00-10:45'")
    ap.add_argument("--cookies", default="cookies.txt")
    ap.add_argument("--font", default="DejaVu Sans")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default="output")
    ap.add_argument("--transcript", default="", help="(test) pakai transcript.json yang sudah ada")
    a = ap.parse_args()
    yes = lambda v: str(v).lower() in ("1", "true", "yes", "y", "on")

    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    src, title = download(a.url, work, a.cookies)
    info = probe(src)
    log(f"Video: {title} — {info['w']}x{info['h']} {info['duration'] / 60:.1f} menit")

    need_tr = yes(a.subtitles) or not a.timestamps.strip()
    if a.transcript:
        shutil.copy(a.transcript, work / "transcript.json")
    tr = transcribe(src, work, a.whisper_model, a.language) if need_tr or a.transcript else \
        {"segments": [], "words": [], "language": a.language}

    manual = bool(a.timestamps.strip())
    if manual:
        clips = parse_manual(a.timestamps, tr["words"])
    else:
        clips = pick_with_llm(tr, a.num_clips, a.min_sec, a.max_sec)
        if not clips:
            clips = pick_heuristic(tr, a.num_clips, a.min_sec, a.max_sec, loudness_curve(src, work))
        clips = sorted(clips, key=lambda c: c.get("score", 0), reverse=True)[: a.num_clips]
    clips = snap(clips, tr, info["duration"], a.min_sec, a.max_sec, strict=not manual)
    if not clips:
        sys.exit("Tidak ada klip yang bisa dibuat (video terlalu pendek / transkrip kosong?).")

    results = []
    for i, c in enumerate(clips, 1):
        log(f"\n=== Klip {i}/{len(clips)}: {fmt_ts(c['start'])} → {fmt_ts(c['end'])}  {c['title']}")
        path = render_clip(src, c, i, work, out, tr["words"], a.crop, yes(a.subtitles),
                           yes(a.title_overlay), yes(a.uppercase), a.font)
        results.append({**c, "file": path.name, "duration": round(c["end"] - c["start"], 1)})

    meta = {"source_title": title, "source_url": a.url, "clips": results}
    (out / "clips.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    md = [f"Sumber: [{title}]({a.url})", ""]
    for r in results:
        md.append(f"- **{r['file']}** — {r['title'] or 'Klip manual'}  \n  `{fmt_ts(r['start'])} → {fmt_ts(r['end'])}` "
                  f"({r['duration']} dtk){' — ' + r['reason'] if r.get('reason') else ''}")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "release_title.txt").write_text(f"Shorts: {title}"[:120])
    log(f"\nSelesai: {len(results)} short di {out}/")


if __name__ == "__main__":
    main()
