#!/usr/bin/env python3
"""Opal-decision-1 on PyTorch (NVIDIA GPU, Apple MPS or CPU): ask a video or an image, give it the options, it decides. It does not generate text.

  python opal_decision.py clip.mp4 "What is the person doing?" "cooking" "dancing" "sleeping"
  python opal_decision.py clip.mp4 "How dangerous is this?" --score "no risk" "low risk" "medium risk" "high risk" "very high risk"

  from opal_decision import OpalDecision
  m = OpalDecision()
  m.decide("clip.mp4", {"action": {"type": "choice", "instructions": "What is the person doing?", "criteria": ["cooking", "dancing", "none of these"]},
                        "risk": {"type": "score", "instructions": "How dangerous is this?", "criteria": ["no risk", "medium risk", "high risk"]}})"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

from opal_head import BOI, EOI, PREFIX, DecisionHead, answer, as_media, check, language, segments, spans, state_text

HERE = Path(__file__).resolve().parent


class OpalDecision:
    def __init__(self, folder=HERE, device=None, dtype=None):
        """device: cuda, mps or cpu (default: the best one available). dtype: bfloat16, or float32 on CPU."""
        from transformers import AutoModel, AutoProcessor
        folder = Path(folder); self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"); self.dtype = dtype or (torch.float32 if self.device == "cpu" else torch.bfloat16)
        self.model = AutoModel.from_pretrained(folder / "backbone", dtype=self.dtype).to(self.device).eval(); p = AutoProcessor.from_pretrained(folder / "backbone"); self.tok, self.image_proc, self.video_proc = p.tokenizer, p.image_processor, p.video_processor
        self.settings = json.loads((folder / "config.json").read_text()); self.head = DecisionHead(folder / "head.safetensors")

    def ids(self, text): return self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.inference_mode()
    def look(self, images, video):
        """What the vision encoder sees -> [(tokens, 768) per frame]"""
        if video: f = self.video_proc(videos=[[np.asarray(x) for x in images]], do_sample_frames=False, max_soft_tokens=self.settings["video"]["soft_tokens_per_frame"], return_tensors="pt"); pv, pos = f["pixel_values_videos"], f["video_position_ids"]
        else: f = self.image_proc(images=images, max_soft_tokens=self.settings["image"]["soft_tokens"], return_tensors="pt"); pv, pos = f["pixel_values"], f["image_position_ids"]
        pv, pos = pv.flatten(0, -3), pos.flatten(0, -3); n = ((pos != -1).all(-1).sum(-1) // self.model.config.vision_config.pooling_kernel_size ** 2).tolist()
        v = self.model.get_image_features(pv.to(self.device, self.dtype), pos.to(self.device)).pooler_output; return list((torch.cat(list(v)) if isinstance(v, (list, tuple)) else v).split(n))

    @torch.inference_mode()
    def logits(self, frames, video, questions):
        """One pass per question, batched."""
        E, rows = self.model.language_model.get_input_embeddings(), []; boi, eoi = self.ids(BOI), self.ids(EOI); emb = lambda ids: E(torch.tensor(ids, device=self.device))
        for q in questions:
            parts = [[2] + self.ids(PREFIX + state_text(video, language(q["instructions"])) + " ")]
            for k, f in enumerate(frames): parts += [(eoi if k else []) + boi, f]
            parts.append(eoi); n = sum(len(x) for x in parts); s = spans(n, q, lambda t: len(self.ids(t))); a, b = segments(q)
            parts[-1] = eoi + self.ids(a) + sum((self.ids(x) for x in b), []) + [1]; rows.append((torch.cat([emb(x) if isinstance(x, list) else x.to(self.dtype) for x in parts]), s))
        x = torch.nn.utils.rnn.pad_sequence([e for e, _ in rows], batch_first=True); mask = torch.nn.utils.rnn.pad_sequence([torch.ones(len(e), dtype=torch.long, device=self.device) for e, _ in rows], batch_first=True)
        h = self.model.language_model(inputs_embeds=x, attention_mask=mask).last_hidden_state.float().cpu().numpy(); return [self.head(h[i, :len(e)], check(q)[0], *s) for i, ((e, s), q) in enumerate(zip(rows, questions))]

    def decide(self, media, questions, start=None, batch=8):
        """media: path of a video or an image, a PIL image, or a list of PIL frames. start: second where a 10 s window begins (long videos).
        questions: {name: {"type": "choice" | "score", "instructions": ..., "criteria": [options]}}  (score: options from lowest to highest)"""
        t = time.time(); qs = list(questions.values()); [check(q) for q in qs]; images, video = as_media(media, start); frames = self.look(images, video); z = []
        for i in range(0, len(qs), batch): z += self.logits(frames, video, qs[i:i + batch])
        return {"answers": {n: answer(q, l, self.settings["temperatures"], video) for (n, q), l in zip(questions.items(), z)}, "ms": round((time.time() - t) * 1000)}


def main():
    a = argparse.ArgumentParser(description="Opal-decision-1 (PyTorch)"); a.add_argument("media", help="video or image"); a.add_argument("question"); a.add_argument("options", nargs="+"); a.add_argument("--score", action="store_true", help="the options are levels, from lowest to highest")
    a.add_argument("--start", type=float, help="long videos: second where the 10 s window begins"); a.add_argument("--model", default=str(HERE)); a.add_argument("--device", help="cuda, mps or cpu"); a = a.parse_args()
    r = OpalDecision(a.model, a.device).decide(a.media, {"q": {"type": "score" if a.score else "choice", "instructions": a.question, "criteria": a.options}}, a.start); x = r["answers"]["q"]
    print(f'{x["answer"]}  ({x["probability"] * 100:.0f}%)  {r["ms"]} ms'); [print(f"  {p * 100:5.1f}%  {k}") for k, p in x["probs"].items()]


if __name__ == "__main__": main()
