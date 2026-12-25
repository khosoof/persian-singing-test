import json, os, subprocess, time, tarfile, urllib.request
from pathlib import Path
import httpx, numpy as np, soundfile as sf

U = "http://127.0.0.1:8001"
OUT = Path("/tmp/out"); OUT.mkdir(exist_ok=True)
LOG = open(OUT / "probe.log", "a")


def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def publish(status):
    (OUT / "status.txt").write_text(status + "\n")
    subprocess.run("tail -n 250 /tmp/ace.log > /tmp/out/ace.log; free -m > /tmp/out/mem.txt; rm -rf /tmp/pub; cp -r /tmp/out /tmp/pub; cd /tmp/pub; git init -q -b results; git add -A; "
                   "git -c user.name=ci -c user.email=ci@users.noreply.github.com commit -qm results; "
                   'git push -qf "https://x-access-token:$TOKEN@github.com/$GITHUB_REPOSITORY" results', shell=True)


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
    t = time.time(); body = dict(body, audio_format="flac", thinking=False, use_cot_language=False, batch_size=1)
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
            if time.time() - t > 5400: raise RuntimeError("timeout")
        if row["status"] == 2: raise RuntimeError("engine failed: " + str(row)[:600])
        res = row["result"]; res = json.loads(res) if isinstance(res, str) else res
        b = c.get(res[0]["file"]).content
    p = Path(f"/tmp/{name}.flac"); p.write_bytes(b)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-b:a", "192k", str(OUT / f"{name}.mp3")], check=True)
    x, sr = sf.read(p); log(name, "took", round(time.time() - t), "s; audio", round(len(x) / sr, 1), "s; rms", round(float(np.sqrt((x ** 2).mean())), 4), "; heard:", hear(p))
    return p


V = "[Verse]\nبیا تا گُل بَراَفشانیم و مِی دَر ساغَر اَندازیم\nفَلَک را سَقف بِشکافیم و طَرحی نُو دَراَندازیم"
JOBS = [
    ("song_female", dict(task_type="text2music", vocal_language="fa", bpm=84, audio_duration=30, lyrics=V, prompt="modern persian pop ballad, romantic, piano, strings, warm female vocal, clear persian pronunciation")),
    ("bed_ney", dict(task_type="text2music", audio_duration=60, bpm=60, lyrics="[Instrumental]", prompt="solo ney flute over soft warm string pad, traditional persian classical, slow, meditative, sparse, cinematic underscore, no drums, instrumental")),
    ("song_trad_male", dict(task_type="text2music", vocal_language="fa", bpm=72, audio_duration=30, lyrics=V, prompt="traditional persian classical music, setar, ney, tombak, male vocal avaz with tahrir, clear persian pronunciation")),
    ("bed_piano", dict(task_type="text2music", audio_duration=60, bpm=62, lyrics="[Instrumental]", prompt="soft felt piano and warm cello, slow, sad, intimate, sparse, cinematic underscore for poetry reading, no drums, instrumental")),
    ("bed_santur", dict(task_type="text2music", audio_duration=60, bpm=66, lyrics="[Instrumental]", prompt="gentle santur and setar with soft string pad, persian, slow, delicate, romantic, spacious, underscore, no drums, instrumental")),
    ("bed_epic", dict(task_type="text2music", audio_duration=60, bpm=80, lyrics="[Instrumental]", prompt="epic cinematic persian, deep daf and low drums, low strings, kamancheh, noble, slow build, underscore, instrumental")),
]
ok = 0
for i, (n, b) in enumerate(JOBS):
    try:
        p = run(n, b); ok += 1
        if n == "song_female":
            publish("running")
            r = run(n + "_repaint", dict(b, task_type="repaint", repainting_start=14, repainting_end=22, chunk_mask_mode="explicit"), p)
    except Exception as e:
        log(n, "ERROR", repr(e)[:800])
        if i == 0 and not ok and "engine" not in repr(e): break
    publish("running")
publish(f"done {ok}/{len(JOBS)}")
