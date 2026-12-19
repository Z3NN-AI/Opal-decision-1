#!/usr/bin/env python3
"""Opal-decision-1 with llama.cpp (Windows, Linux, macOS; CPU or GPU): ask a video or an image, give it the options, it decides.
Needs `llama-server` (llama.cpp 0.8.0 or later) in the PATH, next to this file, or in --server.

  python opal_decision_gguf.py clip.mp4 "What is the person doing?" "cooking" "dancing" "sleeping"
  python opal_decision_gguf.py clip.mp4 "How dangerous is this?" --score "no risk" "low risk" "medium risk" "high risk" "very high risk"

  from opal_decision_gguf import OpalDecision
  with OpalDecision() as m:
      m.decide("clip.mp4", {"action": {"type": "choice", "instructions": "What is the person doing?", "criteria": ["cooking", "dancing", "none of these"]},
                            "risk": {"type": "score", "instructions": "How dangerous is this?", "criteria": ["no risk", "medium risk", "high risk"]}})"""
import argparse, atexit, base64, io, json, math, os, shutil, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np

from opal_head import PREFIX, DecisionHead, answer, as_media, check, language, segments, spans, state_text

HERE = Path(__file__).resolve().parent


def fit(im, tokens):
    """Resize to the largest size with multiples of 48 pixels that gives at most `tokens` vision tokens (Gemma 4 rule)."""
    f = math.sqrt(tokens * 48 * 48 / (im.width * im.height)); w, h = (int(math.floor(f * x / 48)) * 48 for x in im.size)
    if not w: w, h = 48, min(int(im.height / im.width) * 48, tokens * 48)
    if not h: w, h = min(int(im.width / im.height) * 48, tokens * 48), 48
    return im if im.size == (w, h) else im.resize((w, h), 3)


class OpalDecision:
    def __init__(self, folder=HERE, weights=None, server=None, threads=None, gpu=True):
        """weights: GGUF file of the text model (default: bf16 with GPU, Q8_0 on CPU, where bf16 is slow). gpu=False: CPU only."""
        folder = Path(folder); text = sorted(p for p in folder.glob("*.gguf") if not p.name.startswith("mmproj")); self.process = None
        kind = "bf16" if gpu else "Q8_0"; pick = lambda files, k: next((p for p in files if k in p.name), files[0] if files else None)
        weights = Path(weights) if weights else pick(text, kind); vision = pick(sorted(folder.glob("mmproj*.gguf")), "Q8_0" if weights and "Q8_0" in weights.name else "bf16")
        if not weights or not vision: raise FileNotFoundError(f"the GGUF files are not in {folder}")
        if not weights.exists(): weights = folder / weights
        exe = "llama-server.exe" if os.name == "nt" else "llama-server"; server = server or (str(HERE / exe) if (HERE / exe).exists() else shutil.which("llama-server"))
        if not server: raise FileNotFoundError("llama-server not found: install llama.cpp (https://github.com/ggml-org/llama.cpp) or pass server=")
        self.settings = json.loads((folder / "opal_config.json").read_text(encoding="utf-8")); self.head = DecisionHead(folder / "head.safetensors")
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"; self.log = tempfile.TemporaryFile(); n = "4096"
        cmd = [str(server), "-m", str(weights), "--mmproj", str(vision), "--embeddings", "--pooling", "none", "-c", n, "-b", n, "-ub", n, "-np", "1", "--image-min-tokens", "1", "--image-max-tokens", "1120", "--host", "127.0.0.1", "--port", str(port)]
        if threads: cmd += ["-t", str(threads)]
        if not gpu: cmd += ["-ngl", "0", "--no-mmproj-offload", "--device", "none"]
        self.process = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL); atexit.register(self.close); t = time.time()
        while True:
            try: self._get("/health"); break
            except (urllib.error.URLError, OSError):
                if self.process.poll() is not None or time.time() - t > 180:
                    self.log.seek(0); tail = self.log.read().decode("utf-8", "replace")[-1500:]; self.close(); raise RuntimeError("llama-server did not start:\n" + tail)
                time.sleep(.1)
        self.marker = self._get("/props").get("media_marker") or "<__media__>"; self._counts = {}

    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=10) as r: return json.load(r)
    def _post(self, path, body):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r: return json.load(r)
        except urllib.error.HTTPError as e: raise RuntimeError(e.read().decode("utf-8", "replace")[:500]) from None
    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try: self.process.wait(10)
            except subprocess.TimeoutExpired: self.process.kill()
        self.process = None
    def __enter__(self): return self
    def __exit__(self, *a): self.close()

    def count(self, text):
        if text not in self._counts: self._counts[text] = len(self._post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"])
        return self._counts[text]

    def look(self, images, video):
        """Frames at the size the model reads, as PNG in base64."""
        n = self.settings["video"]["soft_tokens_per_frame"] if video else self.settings["image"]["soft_tokens"]; out = []
        for im in images: b = io.BytesIO(); im = fit(im, n); im.save(b, "PNG", compress_level=1); out.append((base64.b64encode(b.getvalue()).decode(), im.width * im.height // 2304))
        return out

    def logits(self, frames, video, questions):
        out = []
        for q in questions:
            state = PREFIX + state_text(video, language(q["instructions"])) + " "; a, b = segments(q); n = 1 + self.count(state) + sum(k + 2 for _, k in frames); s = spans(n, q, self.count)
            r = self._post("/embedding", {"content": {"prompt_string": state + self.marker * len(frames) + a + "".join(b), "multimodal_data": [x for x, _ in frames]}})
            h = np.asarray((r[0] if isinstance(r, list) else r)["embedding"], np.float32)
            if len(h) != s[2][-1][1] + 1: raise RuntimeError(f"unexpected number of tokens: {len(h)} instead of {s[2][-1][1] + 1}")
            out.append(self.head(h, check(q)[0], *s))
        return out

    def decide(self, media, questions, start=None):
        """media: path of a video or an image, a PIL image, or a list of PIL frames. start: second where a 10 s window begins (long videos).
        questions: {name: {"type": "choice" | "score", "instructions": ..., "criteria": [options]}}  (score: options from lowest to highest)"""
        t = time.time(); [check(q) for q in questions.values()]; images, video = as_media(media, start); z = self.logits(self.look(images, video), video, list(questions.values()))
        return {"answers": {n: answer(q, l, self.settings["temperatures"], video) for (n, q), l in zip(questions.items(), z)}, "ms": round((time.time() - t) * 1000)}


def main():
    a = argparse.ArgumentParser(description="Opal-decision-1 (GGUF, llama.cpp)"); a.add_argument("media", help="video or image"); a.add_argument("question"); a.add_argument("options", nargs="+"); a.add_argument("--score", action="store_true", help="the options are levels, from lowest to highest")
    a.add_argument("--start", type=float, help="long videos: second where the 10 s window begins"); a.add_argument("--model", default=str(HERE)); a.add_argument("--weights", help="GGUF file of the text model"); a.add_argument("--server", help="path of llama-server"); a.add_argument("--threads", type=int); a.add_argument("--cpu", action="store_true", help="do not use the GPU"); a = a.parse_args()
    with OpalDecision(a.model, a.weights, a.server, a.threads, not a.cpu) as m: r = m.decide(a.media, {"q": {"type": "score" if a.score else "choice", "instructions": a.question, "criteria": a.options}}, a.start)
    x = r["answers"]["q"]; print(f'{x["answer"]}  ({x["probability"] * 100:.0f}%)  {r["ms"]} ms'); [print(f"  {p * 100:5.1f}%  {k}") for k, p in x["probs"].items()]


if __name__ == "__main__": main()
