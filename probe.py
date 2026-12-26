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
            if time.time() - t > 13500: raise RuntimeError("timeout")
        if row["status"] == 2: raise RuntimeError("engine failed: " + str(row)[:600])
        res = row["result"]; res = json.loads(res) if isinstance(res, str) else res
        b = c.get(res[0]["file"]).content
    p = Path(f"/tmp/{name}.flac"); p.write_bytes(b)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-b:a", "192k", str(OUT / f"{name}.mp3")], check=True)
    x, sr = sf.read(p); log(name, "took", round(time.time() - t), "s; audio", round(len(x) / sr, 1), "s; rms", round(float(np.sqrt((x ** 2).mean())), 4), "; heard:", hear(p))
    return p


SPRING = """[Intro - {i}]

[Verse 1]
باز بَهار اَز راه رِسید
کوچِه پُر اَز عَطرِ یاس
چِشمِ تُو خَندید و دِلَم
رَفت بِه مِهمانیِ ماه

[Pre-Chorus - building energy]
دَستِ مَرا مُحکَم بِگیر
شَب شَبِ رَقص و صِداست

[Chorus - {c}]
بِخَند بِخَند اِی ماهِ مَن
دُنیا بِه کامِ ما شُدِه
بِزَن بِزَن سازِ دِلَم
غوغا بِه پا غوغا شُدِه

[Instrumental Break - {s}]

[Verse 2]
پَنجِرِه‌ها باز و رَها
باد بِه مویَت می‌وَزَد
خَستِگی و غُصِه‌ها
اَز دِلِ ما پَر می‌زَنَد

[Final Chorus - {c}]
بِخَند بِخَند اِی ماهِ مَن
دُنیا بِه کامِ ما شُدِه
بِزَن بِزَن سازِ دِلَم
غوغا بِه پا غوغا شُدِه

[Outro - {i}]"""
FLY = """[Intro - {i}]

[Verse 1 - intimate]
یِک چَمِدان و یِک قَطار
جادِه‌یِ بی‌اِنتِها
مَن بِه خُودَم می‌رِسَم
بَعدِ هِزار ماجَرا

[Pre-Chorus - building energy]
باد مَرا می‌بَرَد
تا دِلِ آسِمان

[Chorus - {c}]
پَرواز کُن پَرواز کُن
اَز مَرزِ این دیوارها
آواز کُن آواز کُن
دَر گوشِ این بیدارها

[Instrumental Break - {s}]

[Verse 2]
سایِه‌یِ مَن خَستِه بود
نور مَرا صِدا زَد
قَلبِ پُر اَز سُکوتَم
باز بِه دَریا زَد

[Final Chorus - {c}]
پَرواز کُن پَرواز کُن
اَز مَرزِ این دیوارها
آواز کُن آواز کُن
دَر گوشِ این بیدارها

[Outro - {i}]"""
HAFEZ = """[Intro - {i}]

[Verse - free rhythm avaz]
بیا تا گُل بَراَفشانیم
و مِی دَر ساغَر اَندازیم
فَلَک را سَقف بِشکافیم
و طَرحی نُو دَراَندازیم

[Instrumental Break - {s}]

[Chorus - {c}]
اَگَر غَم لَشکَر اَنگیزَد
کِه خونِ عاشِقان ریزَد
مَن و ساقی بِه هَم سازیم
و بُنیادَش بَراَندازیم

[Final Chorus - {c}]
بیا تا گُل بَراَفشانیم
و مِی دَر ساغَر اَندازیم

[Outro - {i}]"""
A = {
 "dance": (SPRING, dict(i="santur riff over handclaps", c="catchy - group backing vocals", s="violin and santur call and response"), 108, "D minor", "6",
  "A joyful, irresistibly danceable modern Persian pop song in a rolling 6/8 shesh-o-hasht groove. It opens with a sparkling santur riff over handclaps before tombak, daf and a bouncing bassline kick in with punchy modern drums. A bright, playful female vocal sings an instantly memorable melody with quick ornamental turns, and the chorus explodes with group backing vocals, violins answering every line and syncopated accordion stabs. A lively instrumental break trades phrases between violin and santur over a percussion breakdown, then the final chorus lifts even higher. Festive, colorful, polished radio production."),
 "cinema": (FLY, dict(i="solo piano and distant ney", c="soaring - powerful - layered harmonies", s="cello and electric guitar solo"), 92, "C minor", "4",
  "A cinematic Persian pop-rock ballad with a dramatic arc. It begins almost bare, a fragile solo piano motif and a distant ney, with a close, breathy male vocal telling the story. Pulsing strings and toms enter in the pre-chorus and build tension, then the chorus bursts open with wide drums, driving bass, full string orchestra and a soaring belted vocal melody with layered harmonies. The break features an emotional cello line that turns into a singing electric guitar solo. The second verse adds syncopated string stabs and the last chorus is the biggest moment before the piano motif returns alone. Bold melodic leaps, rich chord changes, huge dynamic contrast."),
 "sonnati": (HAFEZ, dict(i="solo tar improvisation", c="rhythmic - ensemble unison - passionate", s="kamancheh and tar virtuoso duet"), 100, "D minor", "6",
  "A virtuosic Persian classical ensemble piece performed live. A solo tar improvises an expressive microtonal introduction, then a passionate male master vocalist sings an unmetered avaz with rich tahrir ornamentation while kamancheh shadows his phrases. Suddenly tombak and daf launch a driving 6/8 zarbi rhythm and the whole ensemble of tar, santur, kamancheh and ney plays fast unison melodies in between the vocal lines. A dazzling kamancheh and tar duet leads to an ecstatic sama-like climax with thundering daf. Organic acoustic recording, wide dynamics, intricate rhythmic interplay."),
 "electro": (SPRING, dict(i="filtered santur loop and deep synth", c="euphoric - hypnotic hook", s="ney solo over melodic techno drop"), 118, "A minor", "4",
  "A sleek Persian electronic fusion track blending organic house with traditional instruments. A filtered santur loop emerges from deep analog synth pads, then a warm four-on-the-floor kick, shuffled daf samples and a funky, melodic sub-bass create a hypnotic groove. A smooth, seductive female vocal floats on top with chopped vocal echoes used as rhythmic hooks. The pre-chorus strips the drums away and rises with tension before a euphoric chorus with shimmering arpeggios. The drop features an expressive ney solo over melodic techno. Modern, inventive, night-time festival energy with constant evolving layers."),
 "oudrock": (FLY, dict(i="gritty oud riff", c="anthemic - shouted gang vocals", s="oud and distorted guitar duel"), 126, "E minor", "4",
  "An energetic Persian indie rock anthem built around a gritty, syncopated oud riff. Tight live drums, overdriven bass and choppy electric guitars lock into a restless groove with odd rhythmic accents. A raspy, charismatic male vocal moves from half-spoken verses to a huge, anthemic sing-along chorus with shouted gang vocals. The instrumental break is a fiery duel between oud and distorted guitar over daf and floor toms, followed by a sudden quiet moment before the last explosive chorus. Raw, rebellious, full of surprises, wide stereo live-band sound."),
}
arr, lm, seed = os.environ["JOBSET"].split("-")
lyr, tags, bpm, key, ts, cap = A[arr]
L = lyr.format(**tags)
JOBS = [(f"{arr}_{lm}_s{int(seed) + k}", dict(task_type="text2music", vocal_language="fa", audio_duration=130, bpm=bpm, key_scale=key, time_signature=ts, lyrics=L, prompt=cap, seed=int(seed) + k, use_random_seed=False,
         inference_steps=40, guidance_scale=6.0, shift=3.0, **(dict(thinking=True, use_cot_caption=False) if lm == "lm" else {}))) for k in (0, 1)]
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
