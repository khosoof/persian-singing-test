import json, os, subprocess, time, tarfile, urllib.request
from pathlib import Path
import httpx, numpy as np, soundfile as sf

U = "http://127.0.0.1:8001"
OUT = Path("/tmp/out"); OUT.mkdir(exist_ok=True)
LOG = open(OUT / "probe.log", "a")


def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def publish(status):
    subprocess.run(["bash", "publish.sh", status])


ear = None
try:
    import sherpa_onnx as so
    n = "sherpa-onnx-whisper-turbo"
    urllib.request.urlretrieve(f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{n}.tar.bz2", "/tmp/w.tar")
    tarfile.open("/tmp/w.tar").extractall("/tmp", filter="data")
except Exception as e:
    log("no asr", e); so = None


def hear(p):
    if not so: return ""
    d = "/tmp/sherpa-onnx-whisper-turbo/turbo-"
    r = so.OfflineRecognizer.from_whisper(encoder=d + "encoder.int8.onnx", decoder=d + "decoder.int8.onnx", tokens=d + "tokens.txt", language="fa", task="transcribe", num_threads=4)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-t", "28", "-i", str(p), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout
    s = r.create_stream(); s.accept_waveform(16000, np.frombuffer(raw, np.float32)); r.decode_stream(s)
    return s.result.text


def run(name, body, src=None):
    t = time.time(); body = dict(dict(thinking=False), **body, audio_format="flac", use_cot_language=False, batch_size=1)
    with httpx.Client(base_url=U, timeout=600) as c:
        if src:
            r = c.post("/release_task", data={k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in body.items()}, files={"src_audio": ("a.flac", open(src, "rb"), "audio/flac")})
        else:
            r = c.post("/release_task", json=body)
        log(name, "submit", r.status_code, r.text[:300]); r.raise_for_status()
        tid = r.json()["data"]["task_id"]
        while True:
            time.sleep(10)
            row = (c.post("/query_result", json={"task_id_list": [tid]}).json().get("data") or [{}])[0]
            if row.get("status") in (1, 2): break
            if time.time() - t > 14500: raise RuntimeError("timeout")
        if row["status"] == 2: raise RuntimeError("engine failed: " + str(row)[:600])
        res = row["result"]; res = json.loads(res) if isinstance(res, str) else res
        b = c.get(res[0]["file"]).content
    p = Path(f"/tmp/{name}.flac"); p.write_bytes(b)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-b:a", "192k", str(OUT / f"{name}.mp3")], check=True)
    x, sr = sf.read(p); log(name, "took", round(time.time() - t), "s; audio", round(len(x) / sr, 1), "s; rms", round(float(np.sqrt((x ** 2).mean())), 4), "; heard:", hear(p))
    return p


PLAIN = """[Verse]
شب رسید و خانه خاموش
عکس تو روی دیوار
باز هم بی تو نشستم
با دلی خسته و بیدار

[Chorus]
برگرد ای همه جانم
بی تو من بی‌نشانم
هر نفس نام تو را
زیر لب می‌خوانم"""
EZAFE = PLAIN.replace("عکس تو", "عکسِ تو").replace("روی دیوار", "رویِ دیوار").replace("نام تو", "نامِ تو").replace("زیر لب", "زیرِ لب")
FULL = """[Verse]
شَب رِسید و خانِه خاموش
عَکسِ تُو رویِ دیوار
باز هَم بی تُو نِشَستَم
با دِلی خَستِه و بیدار

[Chorus]
بَرگَرد اِی هَمِه جانَم
بی تُو مَن بی‌نِشانَم
هَر نَفَس نامِ تُو را
زیرِ لَب می‌خوانَم"""
LATIN = """[Verse]
shab resid o khaane khaamoosh
akse to rooye divaar
baaz ham bi to neshastam
baa deli khaste o bidaar

[Chorus]
bargard ey hame jaanam
bi to man bi neshaanam
har nafas naame to raa
zire lab mikhaanam"""
HAFEZ = """[Verse]
بیا تا گُل بَراَفشانیم
و مِی دَر ساغَر اَندازیم
فَلَک را سَقف بِشکافیم
و طَرحی نُو دَراَندازیم

[Chorus]
اَگَر غَم لَشکَر اَنگیزَد
کِه خونِ عاشِقان ریزَد
مَن و ساقی بِه هَم سازیم
و بُنیادَش بَراَندازیم"""
F = "intimate persian ballad, live acoustic recording, piano and cello, female singer, natural expressive human voice, breathy, emotional, subtle vibrato, vocal dry and up front, slow, clear diction"
M = "persian acoustic song, live recording, setar and ney, male singer, natural expressive human voice, warm, emotional, vocal dry and up front, slow, clear diction"


def J(name, lyr, prompt, seed, **k):
    return (name, dict(task_type="text2music", vocal_language="fa", audio_duration=50, bpm=72, lyrics=lyr, prompt=prompt, seed=seed, use_random_seed=False, **k))


T = {"plain": PLAIN, "ezafe": EZAFE, "full": FULL, "latin": LATIN}
FP = "emotional persian pop ballad, real human female singer, studio recording, close-mic vocal, breath sounds, natural vibrato and dynamics, piano, cello, acoustic guitar, clear diction"
MP = "persian traditional fusion, real human male singer, warm baritone, close-mic vocal, breath sounds, natural vibrato and tahrir, setar, ney, soft percussion, clear diction"
L = {"shab": FULL, "hafez": HAFEZ}
kind, lyr, voice, seed0 = os.environ["JOBSET"].split("-")
P = FP if voice == "f" else MP
if kind == "xl":
    JOBS = [J(f"xl_{lyr}_{voice}_s{i}", L[lyr], P, i) for i in range(int(seed0), int(seed0) + 6)]
else:
    JOBS = [J(f"xlsft_{lyr}_{voice}_s{i}", L[lyr], P, i, inference_steps=40, guidance_scale=6.0, shift=3.0) for i in range(int(seed0), int(seed0) + 2)]
ok = 0
for i, (n, b) in enumerate(JOBS):
    try:
        p = run(n, b); ok += 1
        if False:
            publish("running")
            r = run(n + "_repaint", dict(b, task_type="repaint", repainting_start=14, repainting_end=22, chunk_mask_mode="explicit"), p)
    except Exception as e:
        log(n, "ERROR", repr(e)[:800])
        if i == 0 and not ok and "engine" not in repr(e): break
    publish("running")
publish(f"done {ok}/{len(JOBS)}")
