"""Opal-decision-1: prompt building and decision head in plain numpy. Shared by the PyTorch, MLX and GGUF versions."""
import json, math, struct
from pathlib import Path

import numpy as np

PREFIX = "task: classification | query: "
BOI, EOI = "<|image>", "<image|>"
TYPES = {"choice": 0, "score": 2}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}


def load_safetensors(path):
    """float32 safetensors -> {name: array}, without extra dependencies."""
    raw = Path(path).read_bytes(); n = struct.unpack("<Q", raw[:8])[0]; head = json.loads(raw[8:8 + n]); head.pop("__metadata__", None)
    return {k: np.frombuffer(raw, "<f4", int(np.prod(v["shape"], dtype=int)), 8 + n + v["data_offsets"][0]).reshape(v["shape"]) for k, v in head.items()}


def check(question):
    """{"type": "choice" | "score", "instructions": str, "criteria": [options]} -> (type, instructions, options)"""
    kind, text, options = question.get("type", "choice"), question.get("instructions"), question.get("criteria")
    if kind not in TYPES: raise ValueError(f"type {kind!r} is not supported: use choice or score")
    if not text: raise ValueError('the question needs "instructions"')
    if not isinstance(options, (list, tuple, dict)) or len(options) < 2: raise ValueError('"criteria" needs at least two options')
    if isinstance(options, dict):
        if kind == "score": raise ValueError('score: "criteria" is a list, from lowest to highest')
        options = [(str(k), str(v or k)) for k, v in options.items()]
    else: options = [(str(o), str(o)) for o in options]
    if len({k for k, _ in options}) < len(options): raise ValueError("repeated options")
    return kind, str(text), options


def segments(question):
    """Text of the question and of each option."""
    kind, text, options = check(question)
    if kind == "score": opts = [f"\nanswer: level {i} of {len(options) - 1}: {d}" for i, (_, d) in enumerate(options)]
    else: opts = [f"\nanswer: {k}: {d}" if k != d else f"\nanswer: {d}" for k, d in options]
    return f"\n{kind} question: {text}", opts


def spans(n_state, question, count):
    """Token ranges of state, question and options. count(text) -> number of tokens."""
    q, opts = segments(question); a = n_state; b = a + count(q); out = []
    for o in opts: s = out[-1][1] if out else b; out.append((s, s + count(o)))
    return (0, n_state), (a, b), out


def _gelu(x): return 0.5 * x * (1 + _erf(x / math.sqrt(2)))


def _erf(x):
    """Abramowitz-Stegun 7.1.26 is not accurate enough here: this uses math.erf element by element (small arrays)."""
    return np.array([math.erf(v) for v in x.ravel().tolist()], np.float32).reshape(x.shape)


def _unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _softmax(x): x = np.exp(x - x.max(-1, keepdims=True)); return x / x.sum(-1, keepdims=True)


class DecisionHead:
    def __init__(self, path): self.w = load_safetensors(path)
    def _lin(self, name, x): return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]
    def _norm(self, name, x):
        d = x - x.mean(-1, keepdims=True); return d / np.sqrt((d * d).mean(-1, keepdims=True) + 1e-5) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _attention(self, name, q, kv, heads=4):
        W, b = self.w[name + ".in_proj_weight"], self.w[name + ".in_proj_bias"]; d = W.shape[1]; p = lambda x, i: (x @ W[i * d:(i + 1) * d].T + b[i * d:(i + 1) * d]).reshape(len(x), heads, d // heads).transpose(1, 0, 2)
        Q, K, V = p(q, 0), p(kv, 1), p(kv, 2); o = _softmax(Q @ K.transpose(0, 2, 1) / math.sqrt(d // heads)) @ V
        return self._lin(name + ".out_proj", o.transpose(1, 0, 2).reshape(len(q), d))

    def __call__(self, hidden, kind, state, question, options):
        """hidden: (tokens, 768) raw outputs of the encoder -> logits, one per option."""
        h = np.asarray(hidden, np.float32); w = self.w; pool = lambda s: _unit(h[s[0]:s[1]].mean(0)); t = TYPES[kind]
        s, q, o = pool(state), pool(question), np.stack([pool(x) for x in options]); S, Q, O = self._lin("base.state_proj", s), self._lin("base.question_proj", q), self._lin("base.option_proj", o)
        field = self._lin("base.field.3", _gelu(self._lin("base.field.0", np.concatenate([S, Q, S * Q])))) + w["base.type_emb.weight"][t]
        field = np.broadcast_to(self._norm("base.field_norm", field), O.shape); opt = self._norm("base.option_norm", O); cap = math.log(100.)
        joint = math.exp(min(float(w["base.log_joint_scale"]), cap)) * (_unit(field) * _unit(opt)).sum(-1)
        residual = self._lin("base.residual.3", _gelu(self._lin("base.residual.0", np.concatenate([field, opt, field * opt, abs(field - opt)], -1))))[:, 0]
        prior = math.exp(min(float(w["base.log_prior_scale"]), cap)) * (_unit(o) @ _unit(s + q)); gate = 1 / (1 + math.exp(-float(w["base.gate"])))
        x = self._lin("refiner.query", np.concatenate([o, np.broadcast_to(q, o.shape)], -1)); kv = self._lin("refiner.key", h)
        for i in range(2):
            x = self._norm(f"refiner.norms.{2 * i}", x + self._attention(f"refiner.attn.{i}", x, kv))
            x = self._norm(f"refiner.norms.{2 * i + 1}", x + self._lin(f"refiner.ffn.{i}.2", _gelu(self._lin(f"refiner.ffn.{i}.0", x))))
        return (prior + gate * (joint + residual) + self._lin("refiner.out", x)[:, 0]) / w["base.temperatures"][t]


def answer(question, logits, temperatures, video):
    """Logits -> calibrated answer."""
    kind, _, options = check(question); t = temperatures["score" if kind == "score" else "choice_video" if video else "choice_image"]
    p = _softmax(np.asarray(logits, np.float64) / t); keys = [k for k, _ in options]; i = int(p.argmax()); r = {"type": kind, "answer": keys[i], "probability": round(float(p[i]), 4), "probs": {k: round(float(x), 4) for k, x in zip(keys, p)}}
    if kind == "score": r["level"] = i
    return r


def read_clip(path, n=4, start=None, seconds=10.0):
    """n frames spread between 5 % and 95 % of the video (or of `seconds` from `start`) -> [PIL image]."""
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(path)); total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0; a, out = 0, []
    if start is not None: size = min(total, max(n, round(seconds * fps))); a = max(0, min(round(start * fps), total - size)); total = size
    for i in np.linspace(total * .05, max(total * .95 - 1, 0), n).round().astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a + i)); ok, f = cap.read()
        if ok: out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not out: raise ValueError(f"could not read the video {path}")
    return out + [out[-1]] * (n - len(out))


def prepare(im, side=640):
    """Video frames: longest side <= 640 and JPEG quality 95, the input the model expects."""
    import io
    from PIL import Image
    if max(im.size) > side: s = side / max(im.size); im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), 3)
    b = io.BytesIO(); im.save(b, "JPEG", quality=95); return Image.open(b).convert("RGB")


def as_media(media, start=None):
    """Path of a video or image, PIL image or list of PIL frames -> ([PIL images], is it a video?)"""
    from PIL import Image, ImageOps
    if isinstance(media, (list, tuple)): return [prepare(x.convert("RGB")) for x in media], True
    if isinstance(media, Image.Image): return [media.convert("RGB")], False
    if Path(media).suffix.lower() in VIDEO_SUFFIXES: return [prepare(x) for x in read_clip(media, start=start)], True
    return [ImageOps.exif_transpose(Image.open(media)).convert("RGB")], False


def state_text(video, language="en"):
    """Short description of the input that goes before the frames."""
    return "workflow:  | state: " + (({"en": "A short video clip.", "es": "Un vídeo corto."}[language]) if video else "A photo.")


def language(text):
    import re
    return "es" if re.search(r"[¿¡ñáéíóú]|\b(el|la|los|las|un|una|de|del|que|en|cuánto|cuánta|dónde|nivel)\b", text.lower()) else "en"
