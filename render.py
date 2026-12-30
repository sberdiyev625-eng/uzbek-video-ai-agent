"""
UzbekVideo renderer — Python + FFmpeg yordamida 1080p H.264/AAC MP4 yaratadi.

Ishlatish:
    python3 render.py [--out outputs/ozbekcha_video_1080p.mp4]
                      [--scenes scene1.png,scene2.png] [--no-tts]

Bosqichlar:
  1. O'zbekcha matn va subtitrlari (config/script.json)
  2. Har bir sahnaga 1920x1080 rasm (Pillow) — animatsiya uchun Ken Burns zoom
  3. Subtitrlar (SRT -> FFmpeg subtitles filtri bilan kuydiriladi)
  4. Fon musiqasi (NumPy sintez) + ixtiyoriy o'zbekcha TTS (OPENAI_API_KEY)
  5. FFmpeg: libx264 + aac, yuv420p, 30 fps -> 1080p MP4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1920, 1080, 30
FONT_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf"

PALETTE = {
    "bg0": (8, 18, 34), "bg1": (18, 44, 72), "teal": (0, 190, 190),
    "amber": (255, 176, 64), "white": (245, 248, 252), "mute": (150, 170, 190),
}


def load_font(size: int, bold: bool = True, serif: bool = False) -> ImageFont.FreeTypeFont:
    for p in (FONT_SERIF if serif else FONT_BOLD, FONT_BOLD, FONT_REG):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise FileNotFoundError("Noto Sans shrifti topilmadi; apt-get install fonts-noto-core,fonts-dejavu-core")


def make_background() -> Image.Image:
    w, h = W // 4, H // 4
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = xx / w * 0.55 + yy / h * 0.45
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for ch in range(3):
        arr[..., ch] = (PALETTE["bg0"][ch] * (1 - g) + PALETTE["bg1"][ch] * g).astype(np.uint8)
    return Image.fromarray(arr, "RGB").resize((W, H), Image.BICUBIC).convert("RGBA")


def wrap(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        test = (cur + " " + wd).strip()
        if draw.textlength(test, font=fnt) <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


def scene_image(scene: dict, idx: int, total: int, bg: Image.Image) -> Image.Image:
    """Bitta sahna uchun 1920x1080 rasm: sarlavha, satr, geometrik animatsiya ko'rinishi."""
    img = bg.copy()
    aur = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ad = ImageDraw.Draw(aur)
    cx, cy = W * 0.78, H * 0.30
    ad.ellipse((cx - 560, cy - 300, cx + 560, cy + 300), fill=PALETTE["teal"] + (44,))
    ad.ellipse((W * 0.14 - 480, H * 0.82 - 240, W * 0.14 + 480, H * 0.82 + 260), fill=PALETTE["amber"] + (38,))
    img = Image.alpha_composite(img, aur.filter(ImageFilter.GaussianBlur(140)))
    d = ImageDraw.Draw(img, "RGBA")

    rng = np.random.default_rng(7 + idx)
    for _ in range(90):
        x, y, r = float(rng.integers(0, W)), float(rng.integers(0, H)), float(rng.uniform(1.2, 3.4))
        d.ellipse((x - r, y - r, x + r, y + r), fill=(190, 235, 255, int(rng.integers(60, 170))))

    m, l = 36, 46
    for (x, y, dx, dy) in [(m, m, 1, 1), (W - m, m, -1, 1), (m, H - m, 1, -1), (W - m, H - m, -1, -1)]:
        d.line((x, y, x + dx * l, y), fill=(255, 255, 255, 85), width=3)
        d.line((x, y, x, y + dy * l), fill=(255, 255, 255, 85), width=3)
    d.text((60, 52), "UZVIDEO", font=load_font(34, True), fill=PALETTE["teal"] + (230,))
    d.text((60, 94), "sun'iy intellekt bilan", font=load_font(30, False), fill=PALETTE["mute"] + (200,))

    kind = scene.get("kind", "bullet")
    if kind == "title":
        f = load_font(124, True, serif=True)
        lines = wrap(d, scene["text"], f, W - 380)
        y = 340
        for line in lines:
            tw = d.textlength(line, font=f)
            x = (W - tw) / 2
            d.text((x + 4, y + 4), line, font=f, fill=(0, 0, 0, 150))
            d.text((x, y), line, font=f, fill=PALETTE["white"] + (255,))
            y += 150
        d.rounded_rectangle(((W - 360) // 2, y + 10, (W + 360) // 2, y + 18), radius=4, fill=PALETTE["amber"] + (230,))
        f2 = load_font(56, False)
        for line in wrap(d, scene.get("sub", ""), f2, W - 420):
            tw = d.textlength(line, font=f2)
            d.text(((W - tw) / 2, y + 50), line, font=f2, fill=PALETTE["teal"] + (230,))
            y += 70
    elif kind == "outro":
        f = load_font(118, True, serif=True)
        lines = wrap(d, scene["text"], f, W - 320)
        y = 360
        for line in lines:
            tw = d.textlength(line, font=f)
            d.text(((W - tw) / 2 + 4, y + 4), line, font=f, fill=(0, 0, 0, 150))
            d.text(((W - tw) / 2, y), line, font=f, fill=PALETTE["white"] + (255,))
            y += 140
        f2 = load_font(54, False)
        for line in wrap(d, scene.get("sub", ""), f2, W - 420):
            tw = d.textlength(line, font=f2)
            d.text(((W - tw) / 2, y + 30), line, font=f2, fill=PALETTE["amber"] + (240,))
            y += 70
    else:
        d.text((180, 250), f"0{idx % 9 + 1}", font=load_font(190, True), fill=PALETTE["amber"] + (205,))
        f = load_font(92, True)
        lines = wrap(d, scene["text"], f, W - 700)
        y = 320
        for line in lines:
            d.text((520, y + 4), line, font=f, fill=(0, 0, 0, 150))
            d.text((520, y), line, font=f, fill=PALETTE["white"] + (255,))
            y += 110
        f2 = load_font(48, False)
        for line in wrap(d, scene.get("sub", ""), f2, W - 760):
            d.text((524, y + 10), line, font=f2, fill=PALETTE["teal"] + (235,))
            y += 62
        d.rounded_rectangle((524, y + 18, 520 + 700, y + 26), radius=4, fill=PALETTE["amber"] + (220,))
        cx, cy = W - 360, H * 0.48
        for k in range(6):
            r = 90 + k * 38
            col = [PALETTE["teal"], PALETTE["amber"], PALETTE["white"]][k % 3]
            d.arc((cx - r, cy - r, cx + r, cy + r), 25 * k, 25 * k + 200,
                  fill=col + (115 - k * 10,), width=7 - (k % 3))
        d.ellipse((cx - 46, cy - 46, cx + 46, cy + 46), fill=PALETTE["amber"] + (205,))
    d.text((60, H - 100), "1080p • 30 fps • o‘zbek tilida", font=load_font(28, False),
           fill=PALETTE["mute"] + (190,))
    return img.convert("RGB")


def synth_music(path: str, duration: float, sr: int = 44100) -> str:
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float64) / sr
    notes = [220.0, 261.63, 329.63, 392.0, 440.0, 329.63, 261.63, 293.66]
    beat = 0.75
    left, right = np.zeros(n), np.zeros(n)
    for i in range(int(duration / beat) + 1):
        f = notes[i % len(notes)]
        start = i * beat
        idx0 = int(start * sr)
        length = int(min(beat * 1.6, duration - start) * sr)
        if length <= 0:
            break
        tt = np.arange(length) / sr
        env = np.exp(-tt * 3.2) * (1 - np.exp(-tt * 45))
        wav = np.sin(2 * np.pi * f * tt) * 0.5 + np.sin(2 * np.pi * f * 2 * tt) * 0.16 + np.sin(2 * np.pi * f * 3 * tt) * 0.06
        seg = wav * env
        left[idx0:idx0 + length] += seg * 0.55
        right[idx0:idx0 + length] += seg * (0.45 if i % 2 else 0.55)
    bass = 55.0 * np.sin(2 * np.pi * 55 * t) * 0.22 * (0.7 + 0.3 * np.sin(2 * np.pi * 0.1 * t))
    left += bass
    right += bass
    noise = np.convolve(np.random.default_rng(3).normal(0, 0.02, n), np.ones(64) / 64, mode="same")
    left += noise
    right += noise
    fade = np.minimum(1.0, t / 0.8) * np.minimum(1.0, (duration - t) / 1.2)
    left *= fade
    right *= fade
    peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
    scale = 0.62 / peak
    stereo = np.empty(n * 2, dtype=np.int16)
    stereo[0::2] = (left * scale * 32767).astype(np.int16)
    stereo[1::2] = (right * scale * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(stereo.tobytes())
    return path


def write_srt(scenes: list[dict], path: str) -> str:
    def ts(sec: float) -> str:
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    with open(path, "w", encoding="utf-8") as fh:
        for i, sc in enumerate(scenes, 1):
            fh.write(f"{i}\n{ts(sc['start'])} --> {ts(sc['start'] + sc['dur'])}\n{sc['sub']}\n\n")
    return path


def maybe_tts(scenes: list[dict], out_dir: str) -> list[str]:
    """OPENAI_API_KEY bo'lsa har bir sahnaga o'zbekcha TTS (gpt-4o-mini-tts)."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        print("[tts] OPENAI_API_KEY yo'q — Nutq ovozi o'rniga sintez musiqa ishlatiladi.")
        return []
    paths = []
    for i, sc in enumerate(scenes):
        text = (sc.get("say") or sc.get("text", "") + ". " + sc.get("sub", "")).strip()
        p = os.path.join(out_dir, f"tts_{i:02d}.mp3")
        try:
            import urllib.request
            req = urllib.request.Request(
                "https://api.openai.com/v1/audio/speech",
                data=json.dumps({"model": "gpt-4o-mini-tts", "voice": "alloy",
                                 "input": text, "response_format": "mp3"}).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp, open(p, "wb") as f:
                f.write(resp.read())
            paths.append(p)
            print(f"[tts] {p} ({os.path.getsize(p)} bayt)")
        except Exception as e:
            print(f"[tts] ogohlantirish: {e}")
            return paths
    return paths


def build(out: str, scenes_png: list[str] | None, use_tts: bool) -> str:
    base = os.path.dirname(os.path.abspath(out)) or "."
    work = os.path.join(base, "work")
    os.makedirs(work, exist_ok=True)
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "config", "script.json"), encoding="utf-8"))
    scenes = cfg["scenes"]
    duration = max(s["start"] + s["dur"] for s in scenes)

    bg = make_background()
    pngs = []
    if scenes_png:
        pngs = scenes_png
    else:
        for i, sc in enumerate(scenes):
            p = os.path.join(work, f"scene_{i:02d}.png")
            scene_image(sc, i, len(scenes), bg).save(p)
            pngs.append(p)
    print(f"[render] {len(pngs)} sahna rasmi tayyor")

    srt = write_srt(scenes, os.path.join(work, "subtitrlar.srt"))
    music = synth_music(os.path.join(work, "musiqa.wav"), duration)
    if use_tts:
        maybe_tts(scenes, work)

    inputs, filters = [], []
    for i, p in enumerate(pngs):
        dur = scenes[i]["dur"]
        frames = int(round(dur * FPS))
        inputs += ["-loop", "1", "-t", f"{dur}", "-i", p]
        filters.append(
            f"[{i}:v]scale=2112:1188:force_original_aspect_ratio=increase,crop=2112:1188,"
            f"zoompan=z='min(zoom+0.0009,1.10)':d={frames}:s={W}x{H}:fps={FPS}[v{i}]"
        )
    n = len(pngs)
    concat_inputs = "".join(f"[v{i}]" for i in range(n))
    style = "FontName=Noto Sans,FontSize=22,PrimaryColour=&H00FFFFFF,OutlineColour=&H80000000,BorderStyle=3,Outline=1,Shadow=0,MarginV=40,Alignment=2,Bold=1"
    filters.append(f"{concat_inputs}concat=n={n}:v=1:a=0,subtitles='{srt}':force_style='{style}',format=yuv420p[vout]")
    audio_idx = n
    inputs += ["-i", music]
    filters.append(f"[{audio_idx}:a]volume=2.2,afade=t=in:st=0:d=0.8,afade=t=out:st={duration - 1.2:.2f}:d=1.2[aout]")

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + inputs + [
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-profile:v", "high", "-level", "4.1",
        "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart", "-shortest", "-t", f"{duration:.2f}", out,
    ]
    print("[ffmpeg]", " ".join(cmd[:12]), "...")
    subprocess.run(cmd, check=True)
    size = os.path.getsize(out)
    print(f"[render] tayyor: {out} ({size / 1024 / 1024:.2f} MiB, {duration:.1f} s)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/ozbekcha_video_1080p.mp4")
    ap.add_argument("--scenes", default="")
    ap.add_argument("--no-tts", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pngs = [p for p in args.scenes.split(",") if p] or None
    build(args.out, pngs, not args.no_tts)


if __name__ == "__main__":
    main()
