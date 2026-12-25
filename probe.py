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
            if time.time() - t > 9500: raise RuntimeError("timeout")
        if row["status"] == 2: raise RuntimeError("engine failed: " + str(row)[:600])
        res = row["result"]; res = json.loads(res) if isinstance(res, str) else res
        b = c.get(res[0]["file"]).content
    p = Path(f"/tmp/{name}.flac"); p.write_bytes(b)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-b:a", "192k", str(OUT / f"{name}.mp3")], check=True)
    x, sr = sf.read(p); log(name, "took", round(time.time() - t), "s; audio", round(len(x) / sr, 1), "s; rms", round(float(np.sqrt((x ** 2).mean())), 4), "; heard:", hear(p))
    return p


PLAIN = """[Verse]
بیا تا گل برافشانیم و می در ساغر اندازیم
فلک را سقف بشکافیم و طرحی نو دراندازیم

[Chorus]
اگر غم لشکر انگیزد که خون عاشقان ریزد
من و ساقی به هم سازیم و بنیادش براندازیم"""
MARKED = """[Verse]
بیا تا گُل بَراَفشانیم و مِی دَر ساغَر اَندازیم
فَلَک را سَقف بِشکافیم و طَرحی نُو دَراَندازیم

[Chorus]
اَگَر غَم لَشکَر اَنگیزَد کِه خونِ عاشِقان ریزَد
مَن و ساقی بِه هَم سازیم و بُنیادَش بَراَندازیم"""
LATIN = """[Verse]
biyâ tâ gol bar afshânim o mey dar sâghar andâzim
falak râ saghf beshkâfim o tarhi now dar andâzim

[Chorus]
agar gham lashkar angizad ke khune âsheghân rizad
man o sâghi be ham sâzim o bonyâdash bar andâzim"""
POP = "modern persian pop ballad, romantic, piano, strings, warm female vocal, vocal up front, clear pronunciation"
TRAD = "traditional persian music, setar, ney, tombak, expressive male vocal, vocal up front, clear pronunciation"
base = dict(task_type="text2music", vocal_language="fa", audio_duration=60)
SETS = {
    "plain": [("song_plain_female", dict(base, bpm=84, lyrics=PLAIN, prompt=POP, seed=11, use_random_seed=False)), ("song_plain_male", dict(base, bpm=76, lyrics=PLAIN, prompt=TRAD, seed=11, use_random_seed=False))],
    "marked": [("song_marked_female", dict(base, bpm=84, lyrics=MARKED, prompt=POP, seed=11, use_random_seed=False)), ("song_marked_male", dict(base, bpm=76, lyrics=MARKED, prompt=TRAD, seed=11, use_random_seed=False))],
    "latin": [("song_latin_female", dict(base, bpm=84, lyrics=LATIN, prompt=POP, seed=11, use_random_seed=False)), ("song_latin_male", dict(base, bpm=76, lyrics=LATIN, prompt=TRAD, seed=11, use_random_seed=False))],
}
JOBS = SETS[os.environ["JOBSET"]]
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
