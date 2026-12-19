#!/usr/bin/env python3
"""Opal-decision-1 on MLX (Apple silicon): ask a video or an image, give it the options, it decides. It does not generate text.

  python opal_decision_mlx.py clip.mp4 "What is the person doing?" "cooking" "dancing" "sleeping"
  python opal_decision_mlx.py clip.mp4 "How dangerous is this?" --score "no risk" "low risk" "medium risk" "high risk" "very high risk"

  from opal_decision_mlx import OpalDecision
  m = OpalDecision()
  m.decide("clip.mp4", {"action": {"type": "choice", "instructions": "What is the person doing?", "criteria": ["cooking", "dancing", "none of these"]},
                        "risk": {"type": "score", "instructions": "How dangerous is this?", "criteria": ["no risk", "medium risk", "high risk"]}})"""
import argparse, json, time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from opal_head import BOI, EOI, PREFIX, DecisionHead, answer, as_media, check, language, segments, spans, state_text

HERE = Path(__file__).resolve().parent


class OpalDecision:
    def __init__(self, folder=HERE, dtype=mx.bfloat16):
        from mlx_vlm.models.embedding_gemma2 import Model, ModelConfig
        from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import EmbeddingGemma2ImageProcessor
        from mlx_vlm.models.embedding_gemma2.video_processing_embedding_gemma2 import EmbeddingGemma2VideoProcessor
        from tokenizers import Tokenizer
        folder = Path(folder); self.config = ModelConfig.from_dict(json.loads((folder / "config.json").read_text())); self.model = Model(self.config)
        self.model.load_weights(list(self.model.sanitize(mx.load(str(folder / "model.safetensors"))).items()), strict=True)
        self.model.set_dtype(dtype); mx.eval(self.model.parameters()); self.model.eval(); self.dtype = dtype
        self.settings = json.loads((folder / "opal_config.json").read_text()); self.head = DecisionHead(folder / "head.safetensors"); self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        p = json.loads((folder / "processor_config.json").read_text()); clean = lambda d: {k: v for k, v in d.items() if k not in ("image_processor_type", "video_processor_type", "processor_class")}
        self.image_proc = EmbeddingGemma2ImageProcessor(**clean(p["image_processor"])); self.image_proc.max_soft_tokens = self.settings["image"]["soft_tokens"]
        self.video_proc = EmbeddingGemma2VideoProcessor(**clean(p["video_processor"])); self.video_proc.max_soft_tokens = self.settings["video"]["soft_tokens_per_frame"]

    def ids(self, text): return self.tok.encode(text, add_special_tokens=False).ids

    def look(self, images, video):
        """What the vision encoder sees -> [(tokens, 768) per frame]"""
        if video: f = self.video_proc(videos=[images], do_sample_frames=False, return_tensors="np"); pv, pos = f["pixel_values_videos"], f["video_position_ids"]
        else: f = self.image_proc(images=images, return_tensors="np"); pv, pos = f["pixel_values"], f["image_position_ids"]
        pos = np.asarray(pos); n = ((pos != -1).all(-1).sum(-1) // self.config.vision_config.pooling_kernel_size ** 2).tolist()
        v = self.model.get_image_features(mx.array(np.asarray(pv)).astype(self.dtype), mx.array(pos)); mx.eval(v); return mx.split(v, np.cumsum(n)[:-1].tolist(), axis=0)

    def logits(self, frames, video, questions):
        """One pass per question, batched."""
        E, rows = self.model.language_model.embed_tokens, []; boi, eoi = self.ids(BOI), self.ids(EOI); scale = mx.array(self.config.text_config.hidden_size ** .5, dtype=self.dtype)
        for q in questions:
            ids = [2] + self.ids(PREFIX + state_text(video, language(q["instructions"])) + " "); parts = [ids]
            for k, f in enumerate(frames): parts += [(eoi if k else []) + boi, f]
            parts.append(eoi); n = sum(len(x) for x in parts); s = spans(n, q, lambda t: len(self.ids(t))); a, b = segments(q)
            parts[-1] = eoi + self.ids(a) + sum((self.ids(x) for x in b), []) + [1]; rows.append((mx.concatenate([E(mx.array(x)) * scale if isinstance(x, list) else x.astype(self.dtype) for x in parts]), s))
        L = max(len(e) for e, _ in rows); pad = E(mx.array([0])) * scale
        x = mx.stack([mx.concatenate([e, mx.repeat(pad, L - len(e), 0)]) if len(e) < L else e for e, _ in rows]); mask = mx.array([[1] * len(e) + [0] * (L - len(e)) for e, _ in rows])
        h = np.array(self.model.language_model(x, mask).astype(mx.float32)); return [self.head(h[i, :len(e)], check(q)[0], *s) for i, ((e, s), q) in enumerate(zip(rows, questions))]

    def decide(self, media, questions, start=None, batch=8):
        """media: path of a video or an image, a PIL image, or a list of PIL frames. start: second where a 10 s window begins (long videos).
        questions: {name: {"type": "choice" | "score", "instructions": ..., "criteria": [options]}}  (score: options from lowest to highest)"""
        t = time.time(); qs = list(questions.values()); [check(q) for q in qs]; images, video = as_media(media, start); frames = self.look(images, video); z = []
        for i in range(0, len(qs), batch): z += self.logits(frames, video, qs[i:i + batch])
        return {"answers": {n: answer(q, l, self.settings["temperatures"], video) for (n, q), l in zip(questions.items(), z)}, "ms": round((time.time() - t) * 1000)}


def main():
    a = argparse.ArgumentParser(description="Opal-decision-1 (MLX)"); a.add_argument("media", help="video or image"); a.add_argument("question"); a.add_argument("options", nargs="+"); a.add_argument("--score", action="store_true", help="the options are levels, from lowest to highest")
    a.add_argument("--start", type=float, help="long videos: second where the 10 s window begins"); a.add_argument("--model", default=str(HERE)); a = a.parse_args()
    r = OpalDecision(a.model).decide(a.media, {"q": {"type": "score" if a.score else "choice", "instructions": a.question, "criteria": a.options}}, a.start); x = r["answers"]["q"]
    print(f'{x["answer"]}  ({x["probability"] * 100:.0f}%)  {r["ms"]} ms'); [print(f"  {p * 100:5.1f}%  {k}") for k, p in x["probs"].items()]


if __name__ == "__main__": main()
