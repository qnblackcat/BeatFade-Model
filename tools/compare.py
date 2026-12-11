"""Compare the Core ML model with PyTorch Beat This! on the test library: logits and final beats/downbeats."""
import os, sys, json, time, numpy as np, torch, coremltools as ct
from beat_this.inference import Audio2Beats, split_predict_aggregate
import subprocess


def load_audio(path):   # ffmpeg reads every format in the library (m4a included)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "22050", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").copy(), 22050

mlpath, root = sys.argv[1], sys.argv[2]
names = [r["track"] for r in json.load(open(sys.argv[3]))]
paths = {f: os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f in names}
ref = Audio2Beats("final0", device="cpu")
units = {"ALL": ct.ComputeUnit.ALL, "CPU": ct.ComputeUnit.CPU_ONLY}
mls = {k: ct.models.MLModel(mlpath, compute_units=u) for k, u in units.items()}


def coreml_model(ml):
    def run(chunk):   # chunk (1, T, 128); T < 1500 only for pieces shorter than 30 s: pad and cut
        t = chunk.shape[1]
        x = np.zeros((1, 1500, 128), np.float32); x[:, :t] = chunk.numpy()
        y = ml.predict({"spect": x})
        return {"beat": torch.tensor(y["beat"][:, :t]), "downbeat": torch.tensor(y["downbeat"][:, :t])}
    return run


def fmeasure(a, b, tol=0.07):
    if len(a) == 0 or len(b) == 0: return float(len(a) == len(b))
    hit = sum(np.min(np.abs(b - x)) <= tol for x in a)
    return 2 * hit / (len(a) + len(b))


for name in names:
    if name not in paths or not name[-4:] in (".mp3", ".m4a"): continue
    sig, sr = load_audio(paths[name])
    spect = ref.signal2spect(sig, sr)
    t0 = time.time(); bt, db = ref.spect2frames(spect); tt = time.time() - t0
    beats_t, down_t = ref.frames2beats(bt, db)
    row = [f"{name[:34]:34s} torch {tt:4.1f}s"]
    for k, ml in mls.items():
        t0 = time.time()
        with torch.inference_mode():
            p = split_predict_aggregate(spect, 1500, 6, "keep_first", coreml_model(ml))
        tc = time.time() - t0
        b, d = ref.frames2beats(p["beat"], p["downbeat"])
        err = float(torch.max(torch.abs(p["beat"] - bt)))
        row.append(f"| {k} {tc:4.2f}s maxdiff {err:5.2f} beatF {fmeasure(beats_t, b):.3f} downF {fmeasure(down_t, d):.3f} n {len(b)}/{len(beats_t)}")
    print(" ".join(row), flush=True)
