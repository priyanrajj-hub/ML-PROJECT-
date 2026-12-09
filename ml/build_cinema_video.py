"""
Produce a cinema-edited, AI-voice-narrated, captioned explainer video
for the Raspberry Pi 4 Edge Network Intrusion Detection System.

Pipeline:
1. Synthesize studio neural AI narration per scene via edge-tts + capture exact
   word/phrase timing boundaries for frame-accurate ASS & WebVTT captions.
2. Render animated motion-graphic scenes & live interactive dashboard recordings
   at 1280x720 via headless Chromium (Playwright).
3. Synthesize a subtle warm ambient synth score in NumPy/SciPy.
4. Assemble with ffmpeg xfade transitions, loudnorm audio mixing, and styled
   burned-in cinema captions -> frontend/public/explainer.mp4 + captions.vtt.
"""

from __future__ import annotations

import asyncio
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import List, Tuple

import edge_tts
import imageio_ffmpeg
import numpy as np
from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = ROOT_DIR / "frontend" / "public"
WORK_DIR = ROOT_DIR / "ml" / "outputs" / "video_build"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CHROMIUM_BIN = "/home/priyanrajj/.local/bin/chromium"
VOICE = "en-US-AndrewMultilingualNeural"

SCENES = [
    {
        "id": "01_intro",
        "title": "01 · Local-First Raspberry Pi 4 Edge Gateway",
        "text": (
            "Modern home and campus networks carry encrypted traffic across dozens of devices. "
            "Cloud intrusion detection adds latency and exposes private payloads. "
            "Meet rpi4-ids-gw, a local-first, two-stage machine learning gateway running directly on a Raspberry Pi 4."
        ),
    },
    {
        "id": "02_features",
        "title": "02 · 5-Second Windowing & 18 Behavioural Features",
        "text": (
            "Stage one captures live bridge traffic into five-second windows per source IP. "
            "It extracts eighteen statistical features — packet rates, byte ratios, inter-arrival timing, and TCP flags — "
            "while completely stripping payloads, IP addresses, ports, and timestamps for privacy."
        ),
    },
    {
        "id": "03_stage1",
        "title": "03 · Chronological Split & Stage 1 Random Forest",
        "text": (
            "To eliminate temporal leakage, CSE-CIC-IDS2018 is split strictly chronologically into earlier training, "
            "benign validation, and later test traffic. Stage one runs a balanced Random Forest of one hundred twenty trees, "
            "detecting known DoS, DDoS, and Brute Force attacks with eighty-nine point five percent macro F1."
        ),
    },
    {
        "id": "04_stage2",
        "title": "04 · Stage 2 Isolation Forest & Zero-Day Detection",
        "text": (
            "Supervised models alone miss unseen attacks. Whenever Stage one predicts Benign, "
            "Stage two scores the flow with an Isolation Forest fitted exclusively on normal training traffic. "
            "Calibrated to a one percent false-alarm threshold on benign validation, it flags unseen DoS bursts as Unknown anomaly."
        ),
    },
    {
        "id": "05_edge",
        "title": "05 · Real-Time Edge Latency & Deployment Summary",
        "text": (
            "Each five-second window is scored in under fifteen milliseconds — over three hundred times faster than the real-time budget — "
            "using under one hundred ninety megabytes of memory. Explore the live gateway, LOAO benchmarks, and sandbox right here."
        ),
    },
]


def _ffprobe_duration(media_path: Path) -> float:
    out = subprocess.run(
        [FFMPEG, "-i", str(media_path)],
        capture_output=True,
        text=True,
    ).stderr
    for line in out.splitlines():
        if "Duration:" in line:
            t_str = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t_str.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 10.0


async def _synth_audio() -> List[dict]:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    audio_dir = WORK_DIR / "audio"
    audio_dir.mkdir(exist_ok=True)

    results = []
    for sc in SCENES:
        mp3_path = audio_dir / f"{sc['id']}.mp3"
        comm = edge_tts.Communicate(sc["text"], VOICE, rate="+4%", boundary="WordBoundary")
        word_events: List[Tuple[float, float, str]] = []
        with open(mp3_path, "wb") as f:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    start_s = chunk["offset"] / 10_000_000.0
                    dur_s = chunk["duration"] / 10_000_000.0
                    word_events.append((start_s, start_s + dur_s, chunk["text"]))
        dur = _ffprobe_duration(mp3_path)
        results.append({**sc, "mp3": mp3_path, "duration": dur, "words": word_events})
    return results


def _group_phrases(words: List[Tuple[float, float, str]], max_words: int = 8) -> List[Tuple[float, float, str]]:
    if not words:
        return []
    phrases = []
    buf: List[Tuple[float, float, str]] = []
    for w in words:
        buf.append(w)
        ends_punct = w[2].endswith((".", ",", "—", ";"))
        if len(buf) >= max_words or (ends_punct and len(buf) >= 4):
            phrases.append((buf[0][0], buf[-1][1], " ".join(x[2] for x in buf)))
            buf = []
    if buf:
        phrases.append((buf[0][0], buf[-1][1], " ".join(x[2] for x in buf)))
    return phrases


def _fmt_ass_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _fmt_vtt_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _build_subtitles(scene_data: List[dict], xfade_sec: float) -> tuple[Path, Path]:
    ass_path = WORK_DIR / "captions.ass"
    vtt_path = PUBLIC_DIR / "captions.vtt"

    ass_lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1280",
        "PlayResY: 720",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Cinema,DejaVu Sans,28,&H00F8FAFC,&H000000FF,&H000C0E14,&HD20C0E14,-1,0,0,0,100,100,0.3,0,3,8,0,2,80,80,36,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    vtt_lines = ["WEBVTT", ""]

    cursor = 0.0
    all_cues: List[Tuple[float, float, str]] = []
    for idx, sc in enumerate(scene_data):
        phrases = _group_phrases(sc["words"])
        if not phrases:
            phrases = [(0.2, sc["duration"] - 0.2, sc["text"])]
        for st, en, txt in phrases:
            g_st = max(0.0, cursor + st)
            g_en = cursor + min(sc["duration"] + 0.2, en + 0.22)
            all_cues.append((g_st, g_en, txt.replace("{", "").replace("}", "")))
        cursor += sc["duration"] + (0.65 - xfade_sec if idx < len(scene_data) - 1 else 0.0)

    # Prevent consecutive subtitle cue overlaps
    for i, (g_st, g_en, clean_txt) in enumerate(all_cues):
        if i + 1 < len(all_cues):
            g_en = min(g_en, max(g_st + 0.25, all_cues[i + 1][0] - 0.05))
        ass_lines.append(f"Dialogue: 0,{_fmt_ass_time(g_st)},{_fmt_ass_time(g_en)},Cinema,,0,0,0,,{clean_txt}")
        vtt_lines.append(f"{_fmt_vtt_time(g_st)} --> {_fmt_vtt_time(g_en)}")
        vtt_lines.append(clean_txt)
        vtt_lines.append("")

    ass_path.write_text("\n".join(ass_lines), encoding="utf-8")
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")
    return ass_path, vtt_path


def _motion_scene_html(scene_id: str) -> str:
    if scene_id == "01_intro":
        return """<!doctype html><html><head><style>
        body{margin:0;background:#0c0e14;color:#eef2f6;font-family:Inter,system-ui,sans-serif;overflow:hidden;width:1280px;height:720px;display:flex;align-items:center;justify-content:center}
        canvas{position:fixed;inset:0;z-index:0}
        .wrap{position:relative;z-index:2;max-width:980px;padding:48px;animation:fadeUp 1s ease-out both}
        .tag{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:6px;border:1px solid #2b3550;background:#141824;color:#60a5fa;font-family:monospace;font-size:14px;letter-spacing:1.2px;text-transform:uppercase}
        h1{font-size:58px;line-height:1.1;margin:20px 0 16px;font-weight:700;letter-spacing:-1.2px}
        h1 span{color:#3b82f6}
        p{font-size:22px;line-height:1.5;color:#94a3b8;max-width:820px;margin:0}
        .cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:34px}
        .c{background:#13161f;border:1px solid #252b3b;border-left:3px solid #3b82f6;border-radius:8px;padding:18px;animation:fadeUp 1.1s ease-out both}
        .c b{display:block;font-size:16px;color:#fff;margin-bottom:4px}
        .c span{font-size:14px;color:#94a3b8;font-family:monospace}
        @keyframes fadeUp{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:translateY(0)}}
        </style></head><body><canvas id="bg"></canvas>
        <div class="wrap">
          <div class="tag">● Raspberry Pi 4 Gateway · CSE-CIC-IDS2018</div>
          <h1>Local-First <span>Two-Stage Cascade</span><br/>Network Intrusion Detection</h1>
          <p>Detecting known attacks &amp; unseen zero-day anomalies directly on the LAN edge — with zero cloud round-trip and zero payload inspection.</p>
          <div class="cards">
            <div class="c"><b>No Payload Inspection</b><span>Works on TLS 1.3 encrypted LANs</span></div>
            <div class="c" style="border-left-color:#22c55e"><b>Stage 1 · Random Forest</b><span>89.5% Macro-F1 on known families</span></div>
            <div class="c" style="border-left-color:#8b5cf6"><b>Stage 2 · Isolation Forest</b><span>Zero-day guard @ 1% target FPR</span></div>
          </div>
        </div>
        <script>
        const cv=document.getElementById('bg'),ctx=cv.getContext('2d');cv.width=1280;cv.height=720;
        const pts=Array.from({length:48},()=>({x:Math.random()*1280,y:Math.random()*720,vx:(Math.random()-.5)*.9,vy:(Math.random()-.5)*.9}));
        function loop(){ctx.clearRect(0,0,1280,720);ctx.fillStyle='#0c0e14';ctx.fillRect(0,0,1280,720);
        for(let i=0;i<pts.length;i++){const p=pts[i];p.x+=p.vx;p.y+=p.vy;if(p.x<0||p.x>1280)p.vx*=-1;if(p.y<0||p.y>720)p.vy*=-1;
        ctx.fillStyle='rgba(59,130,246,0.45)';ctx.beginPath();ctx.arc(p.x,p.y,2.2,0,6.28);ctx.fill();
        for(let j=i+1;j<pts.length;j++){const q=pts[j],d=Math.hypot(p.x-q.x,p.y-q.y);
        if(d<150){ctx.strokeStyle=`rgba(59,130,246,${(1-d/150)*0.16})`;ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();}}}
        requestAnimationFrame(loop);}loop();
        </script></body></html>"""

    return """<!doctype html><html><head><style>
    body{margin:0;background:#0c0e14;color:#eef2f6;font-family:Inter,system-ui,sans-serif;width:1280px;height:720px;display:flex;align-items:center;justify-content:center}
    .box{width:1080px;background:#13161f;border:1px solid #232838;border-radius:10px;padding:36px}
    .hdr{font-family:monospace;font-size:13px;color:#60a5fa;text-transform:uppercase;letter-spacing:1.2px}
    h2{font-size:36px;margin:10px 0 24px;font-weight:700}
    .row{display:grid;grid-template-columns:1fr 60px 1fr;align-items:center;gap:12px}
    .panel{background:#181c27;border:1px solid #262c3d;border-radius:8px;padding:22px}
    .drop{border-left:3px solid #ef4444}
    .keep{border-left:3px solid #22c55e}
    .pill{display:inline-block;font-family:monospace;font-size:13px;padding:5px 10px;border-radius:5px;margin:4px}
    .d-pill{background:rgba(239,68,68,.12);color:#fca5a5;border:1px solid rgba(239,68,68,.35);text-decoration:line-through}
    .k-pill{background:rgba(34,197,94,.12);color:#86efac;border:1px solid rgba(34,197,94,.35)}
    .arr{text-align:center;font-size:28px;color:#3b82f6;font-weight:700;animation:pulse 1.2s infinite}
    @keyframes pulse{0%,100%{opacity:.4}50%{opacity:1}}
    </style></head><body><div class="box">
      <div class="hdr">Stage 01–02 · Privacy-Preserving 5s Behavioural Feature Pipeline</div>
      <h2>Stripping Identifiers Before Any Model Sees Traffic</h2>
      <div class="row">
        <div class="panel drop">
          <div style="font-weight:600;margin-bottom:10px;color:#f87171">Dropped Identifiers &amp; Payload</div>
          <span class="pill d-pill">Packet Payload</span>
          <span class="pill d-pill">Src IP</span>
          <span class="pill d-pill">Dst IP</span>
          <span class="pill d-pill">Src / Dst Port</span>
          <span class="pill d-pill">Flow ID</span>
          <span class="pill d-pill">Timestamp (split only)</span>
        </div>
        <div class="arr">→</div>
        <div class="panel keep">
          <div style="font-weight:600;margin-bottom:10px;color:#4ade80">18 Behavioural Features (5s Window)</div>
          <span class="pill k-pill">Flow Pkts/s &amp; Byts/s</span>
          <span class="pill k-pill">Fwd/Bwd Counts</span>
          <span class="pill k-pill">Pkt Len Mean &amp; Std</span>
          <span class="pill k-pill">Flow IAT Mean/Std/Max</span>
          <span class="pill k-pill">FIN · SYN · RST · ACK Flags</span>
        </div>
      </div>
    </div></body></html>"""


def _record_scenes(scene_data: List[dict]) -> List[Path]:
    raw_dir = WORK_DIR / "raw_video"
    mp4_dir = WORK_DIR / "scene_mp4"
    raw_dir.mkdir(parents=True, exist_ok=True)
    mp4_dir.mkdir(parents=True, exist_ok=True)

    recorded_mp4s: List[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROMIUM_BIN, headless=True)

        for sc in scene_data:
            sid = sc["id"]
            target_dur = sc["duration"] + 0.65
            ctx = browser.new_context(
                viewport={"width": 1280, "height": 720},
                record_video_dir=str(raw_dir),
                record_video_size={"width": 1280, "height": 720},
            )
            page = ctx.new_page()

            if sid in ("01_intro", "02_features"):
                page.set_content(_motion_scene_html(sid))
                page.wait_for_timeout(int(target_dur * 1000))
                if sid == "01_intro":
                    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(PUBLIC_DIR / "explainer_poster.png"))

            elif sid == "03_stage1":
                page.goto("http://127.0.0.1:8000", wait_until="networkidle")
                page.wait_for_timeout(2000)
                page.get_by_role("button", name="Time-Split Eval").click()
                page.wait_for_timeout(3500)
                page.mouse.wheel(0, 420)
                page.wait_for_timeout(max(2000, int((target_dur - 5.5) * 1000)))

            elif sid == "04_stage2":
                page.goto("http://127.0.0.1:8000", wait_until="networkidle")
                page.wait_for_timeout(1500)
                page.get_by_role("button", name="Flow Sandbox").click()
                page.wait_for_timeout(1500)
                page.get_by_role("button", name="Demo: Real DoS on LOAO (Unseen) Model").click()
                page.wait_for_timeout(3500)
                page.get_by_role("button", name="Zero-Day (LOAO)").click()
                page.wait_for_timeout(max(2000, int((target_dur - 6.5) * 1000)))

            elif sid == "05_edge":
                page.goto("http://127.0.0.1:8000", wait_until="networkidle")
                page.wait_for_timeout(1200)
                page.get_by_role("button", name="Pi 4 Benchmark & Features").click()
                page.wait_for_timeout(1200)
                page.get_by_role("button", name="Run Live 300-Window Benchmark").click()
                page.wait_for_timeout(3200)
                page.get_by_role("button", name="Live Gateway").click()
                page.wait_for_timeout(max(2000, int((target_dur - 5.6) * 1000)))

            vid_path = Path(page.video.path())
            ctx.close()

            # Trim/re-encode exact scene length at 30fps
            out_mp4 = mp4_dir / f"{sid}.mp4"
            subprocess.run(
                [
                    FFMPEG, "-y",
                    "-i", str(vid_path),
                    "-t", f"{target_dur:.3f}",
                    "-vf", "fps=30,scale=1280:720,format=yuv420p",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                    str(out_mp4),
                ],
                check=True,
                capture_output=True,
            )
            recorded_mp4s.append(out_mp4)
        browser.close()
    return recorded_mp4s


def _generate_ambient_bed(total_dur: float) -> Path:
    sr = 44100
    n = int(total_dur * sr)
    t = np.linspace(0, total_dur, n, endpoint=False)
    # Warm minor/pentatonic ambient pad (A2, E3, B3, C#4) with slow LFO breathing
    freqs = [110.0, 164.81, 246.94, 277.18]
    pad = np.zeros_like(t)
    for i, f in enumerate(freqs):
        lfo = 0.65 + 0.35 * np.sin(2 * np.pi * (0.08 + i * 0.03) * t)
        pad += np.sin(2 * np.pi * f * t) * lfo * (0.35 / (i + 1))

    # Gentle fade in/out
    fade = min(sr * 2, n // 4)
    pad[:fade] *= np.linspace(0, 1, fade)
    pad[-fade:] *= np.linspace(1, 0, fade)
    pcm = np.clip(pad * 0.14 * 32767, -32767, 32767).astype(np.int16)

    wav_path = WORK_DIR / "ambient_bed.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return wav_path


def _compose_final(scene_data: List[dict], scene_mp4s: List[Path], ass_path: Path) -> Path:
    xfade_sec = 0.5
    padded_dir = WORK_DIR / "scene_padded"
    padded_dir.mkdir(exist_ok=True)

    # Normalize every scene to exact constant 30fps CFR & exact target_dur (cloning final frame if shorter)
    padded_mp4s: List[Path] = []
    scene_durs: List[float] = []
    for sc, p in zip(scene_data, scene_mp4s):
        target_dur = sc["duration"] + 0.65
        scene_durs.append(target_dur)
        out_p = padded_dir / p.name
        subprocess.run(
            [
                FFMPEG, "-y",
                "-i", str(p),
                "-vf", f"fps=30,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=10,trim=duration={target_dur:.3f}",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                str(out_p),
            ],
            check=True,
            capture_output=True,
        )
        padded_mp4s.append(out_p)

    # 1. Concatenate video with smooth xfade dissolves
    v_inputs = []
    for p in padded_mp4s:
        v_inputs.extend(["-i", str(p)])

    filter_parts = []
    offsets = []
    cur = 0.0
    for i in range(len(scene_durs) - 1):
        cur += scene_durs[i] - xfade_sec
        offsets.append(cur)

    last_lbl = "[0:v]"
    transitions = ["fade", "slideleft", "fade", "smoothleft"]
    for i in range(1, len(padded_mp4s)):
        nxt = f"[{i}:v]"
        out_lbl = f"[vx{i}]"
        tr = transitions[(i - 1) % len(transitions)]
        filter_parts.append(f"{last_lbl}{nxt}xfade=transition={tr}:duration={xfade_sec}:offset={offsets[i-1]:.3f}{out_lbl}")
        last_lbl = out_lbl

    # Burn styled ASS captions on top of composited video
    ass_escaped = str(ass_path).replace("\\", "/").replace(":", "\\:")
    filter_parts.append(f"{last_lbl}ass='{ass_escaped}'[vout]")

    # 2. Build voice track aligned to each scene start time
    a_inputs = []
    a_filter = []
    scene_start = 0.0
    for idx, sc in enumerate(scene_data):
        a_inputs.extend(["-i", str(sc["mp3"])])
        delay_ms = int(round(scene_start * 1000))
        a_filter.append(f"[{len(padded_mp4s) + idx}:a]adelay={delay_ms}|{delay_ms}[va{idx}]")
        scene_start += scene_durs[idx] - xfade_sec

    total_dur = sum(scene_durs) - xfade_sec * (len(scene_durs) - 1)
    ambient_wav = _generate_ambient_bed(total_dur + 1.0)
    bed_idx = len(padded_mp4s) + len(scene_data)

    voice_mix_inputs = "".join(f"[va{i}]" for i in range(len(scene_data)))
    a_filter.append(f"{voice_mix_inputs}amix=inputs={len(scene_data)}:normalize=0,loudnorm=I=-16:TP=-1.5[vnorm]")
    a_filter.append(f"[{bed_idx}:a]volume=0.20[amb]")
    a_filter.append("[vnorm][amb]amix=inputs=2:duration=first:normalize=0[aout]")

    full_filter = ";".join(filter_parts + a_filter)
    final_mp4 = PUBLIC_DIR / "explainer.mp4"

    cmd = [
        FFMPEG, "-y",
        *v_inputs,
        *a_inputs,
        "-i", str(ambient_wav),
        "-filter_complex", full_filter,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        str(final_mp4),
    ]
    subprocess.run(cmd, check=True)
    return final_mp4


def main() -> None:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Synthesizing AI narration + word timestamps via edge-tts...")
    scene_data = asyncio.run(_synth_audio())

    print("2/4 Building styled ASS + WebVTT captions...")
    ass_path, vtt_path = _build_subtitles(scene_data, xfade_sec=0.5)

    print("3/4 Recording motion graphics & live app scenes in Chromium...")
    scene_mp4s = _record_scenes(scene_data)

    print("4/4 Compositing final cinema explainer MP4 with xfade + ambient mix...")
    final_mp4 = _compose_final(scene_data, scene_mp4s, ass_path)

    dur = _ffprobe_duration(final_mp4)
    size_mb = final_mp4.stat().st_size / (1024 * 1024)
    print(f"Done! Created {final_mp4} ({size_mb:.2f} MB, {dur:.1f}s) and {vtt_path}")


if __name__ == "__main__":
    main()
