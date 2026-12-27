"""Song -> stems -> sing it again in another voice -> remix. The reference voices here are synthetic."""
import os, subprocess, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, librosa

H, O, W = Path.home(), Path("/tmp/out"), Path("/tmp/w"); O.mkdir(exist_ok=True); W.mkdir(exist_ok=True)
src, engine = os.environ["SRC"], os.environ["ENGINE"]
log = open(O / "probe.log", "a")
def say(*a): s = " ".join(map(str, a)); print(s, flush=True); log.write(s + "\n"); log.flush()
def sh(*a, **k):
    t = time.time(); r = subprocess.run([str(x) for x in a], capture_output=True, text=True, **k)
    say("$", " ".join(map(str, a))[:140], "->", r.returncode, round(time.time() - t), "s")
    if r.returncode: say((r.stdout + r.stderr)[-2500:]); raise SystemExit(1)
mp3 = lambda a, b: subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a), "-b:a", "192k", str(b)], check=True)

sh("ffmpeg", "-v", "error", "-y", "-i", f"svc/src_{src}.mp3", "-ss", os.environ.get("START", "0"), "-t", os.environ.get("DUR", "130"), "-ar", 44100, W / "song.wav")
sh(sys.executable, "-m", "demucs", "-n", "htdemucs_ft", "--two-stems", "vocals", "-o", W / "d", W / "song.wav")
V, B = W / "d/htdemucs_ft/song/vocals.wav", W / "d/htdemucs_ft/song/no_vocals.wav"
mp3(V, O / f"{src}_vocal_original.mp3")
for ref in os.environ.get("REFS", "reza,amir").split(","):
    R = W / f"{ref}.wav"; sh("ffmpeg", "-v", "error", "-y", "-i", f"svc/ref_{ref}.flac", "-ac", 1, "-t", 15, R)
    f0 = lambda p: np.nanmedian(librosa.pyin(librosa.load(p, sr=16000, duration=60)[0], fmin=65, fmax=800, sr=16000)[0])
    a, b = f0(V), f0(R)
    shift = -12 if a / b > 2.6 else 0          # whole octaves only, so the voice stays in tune with the music
    say(ref, "median f0 song", round(a), "ref", round(b), "shift", shift)
    if engine == "soulx":
        S = H / "SoulX-Singer"; E = dict(os.environ, PYTHONPATH=str(S))
        code = ("import sys;from preprocess.tools.f0_extraction import F0Extractor as F;e=F('pretrained_models/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt',device='cpu');"
                f"e.process('{R}',f0_path='{W}/r.npy');e.process('{V}',f0_path='{W}/v.npy')")
        sh(sys.executable, "-c", code, cwd=S, env=E)
        sh(sys.executable, "-m", "cli.inference_svc", "--device", "cpu", "--model_path", "pretrained_models/SoulX-Singer/model-svc.pt", "--config", "soulxsinger/config/soulxsinger.yaml",
           "--prompt_wav_path", R, "--target_wav_path", V, "--prompt_f0_path", W / "r.npy", "--target_f0_path", W / "v.npy", "--save_dir", W / "g", "--pitch_shift", shift, "--n_steps", os.environ.get("STEPS", "32"), cwd=S, env=E)
        g = W / "g/generated.wav"
    else:
        S = H / "seed-vc"; g0 = W / f"seed_{ref}"
        sh(sys.executable, "inference.py", "--source", V, "--target", R, "--output", g0, "--diffusion-steps", os.environ.get("STEPS", "35"), "--f0-condition", "True", "--auto-f0-adjust", "False", "--semi-tone-shift", shift, "--fp16", "False", cwd=S)
        g = next(g0.glob("*.wav"))
    y, _ = librosa.load(g, sr=44100); m, _ = sf.read(B, always_2d=True); o, _ = sf.read(V, always_2d=True)
    n = min(len(y), len(m)); y = y[:n]; rms = lambda x: np.sqrt((x[np.abs(x) > .01] ** 2).mean()); y = y * rms(o.mean(1)) / rms(y)
    mix = m[:n] + y[:n, None]; mix *= min(1, .97 / np.abs(mix).max())
    sf.write(W / "v.wav", y, 44100); sf.write(W / "m.wav", mix, 44100)
    mp3(W / "v.wav", O / f"{src}_{engine}_{ref}_vocal.mp3"); mp3(W / "m.wav", O / f"{src}_{engine}_{ref}_mix.mp3"); say("OK", src, engine, ref)
