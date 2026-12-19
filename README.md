# Opal-decision-1

**Ask a video. Give it the options. It looks and decides.**

![Opal answering questions about short clips](media/choose.gif)

Opal-decision-1 is a small decision model for **video and images**. You write a question and the possible answers, and it
tells you which one it sees and how sure it is. It does not generate text, so it never rambles: you always get one of your
options, in about half a second, on your own machine.

Author: zen-ai (Z3NN001).

| Format | Runs on |
|---|---|
| [PyTorch bf16](https://huggingface.co/Z3NN001/Opal-decision-1-bf16) | NVIDIA GPU, Apple MPS or CPU |
| [MLX bf16](https://huggingface.co/Z3NN001/Opal-decision-1-MLX-bf16) | Apple GPU (Mac) |
| [GGUF bf16 and Q8_0](https://huggingface.co/Z3NN001/Opal-decision-1-GGUF) | llama.cpp: Windows, Linux, macOS |

## What it does

- **Chooses** between the options you write: what is happening, where, with what, who, what colour, what comes next.
- **Rates** from less to more: danger, effort, speed, or any scale you write.
- **Answers several questions about the same clip.**
- **Knows when the answer is not there:** add "none of these" to your options.
- **Reads text on the screen:** titles, captions, signs, dates. You give the options, it picks the one it sees.
- **Finds the moment in a long video:** ask the same question along the video and see where the answer changes.
- **Gives a confidence with every answer**, one percentage per option.
- **Speaks English and Spanish**, and it also understands questions in French, Italian and German.
- **Private:** no internet, no API. Your videos never leave your machine. About 440 M parameters.

## See it in action

**Find the moment.** One question, a 15-minute video.

![Finding when a person holds a phone in a 15-minute video](media/find-the-moment.gif)

*Video: Prince Canuma, "I Built a Free JARVIS That Controls My Entire Mac".*

| Read what is on the screen | Several questions at once |
|---|---|
| <img src="media/read-text.gif" width="400" alt="Reading a title, a sign, a date and a caption"> | <img src="media/several-questions.gif" width="400" alt="Four questions about one clip"> |
| **Rate from less to more** | **None of these** |
| <img src="media/rate.gif" width="400" alt="Rating danger and effort in five levels"> | <img src="media/none-of-these.gif" width="400" alt="Answering none of these when the right option is missing"> |

*Text example: compilation video by ZonaHumor.*

## What you can use it for

- **Sort and tag videos or photos** with your own questions, without teaching it anything.
- **Route and filter:** decide what goes where, with a confidence you can put a threshold on.
- **Jump to a moment** in a recording, a class or a match.
- **Check what a sign, a title or a caption says** against a list.
- **Give eyes to an agent or an app:** it asks, Opal answers with one of its options.

## Results

Every test clip was kept apart from the training data: no clip is in both.

| Test | Result |
|---|---|
| Questions in Spanish about 24 random videos, 4 options each | **75 of 80** |
| Text on screen, with look-alike options (one video) | **19 of 19** |
| The same 15 questions in Italian, French and German | **15, 14 and 14 of 15** |
| Naming the action, 10 options, English | **86 %** |
| Naming the action, 10 options, Spanish | **88 %** |

How often it agrees with a much larger vision model, on about 590 of those test clips, asked in English and in Spanish:

| Question | Agreement |
|---|---|
| Where is it? | **96 %** |
| Which object appears? | **91 %** |
| How many people? | **86 %** |
| Any question about the clip | **85 %** |
| How close is the shot? | **85 %** |
| How much effort? (5 levels) | **74 %**, and 99 % within one level |
| How fast? (5 levels) | **65 %**, and 98 % within one level |

**Speed** on a Mac mini M4: about 0.5 s per clip with MLX and 0.65 s with PyTorch, several questions included; with GGUF, about
0.5 s per question on the GPU and 3 s on the CPU alone.

## Usage

Download the version for your computer and ask. Each model page has its own instructions. The code is also here, in
[`pytorch/`](pytorch), [`mlx/`](mlx) and [`gguf/`](gguf): it needs the weights from Hugging Face, so pass their folder with `--model`.

```bash
# Mac with Apple silicon
hf download Z3NN001/Opal-decision-1-MLX-bf16 --local-dir Opal-decision-1-MLX-bf16
pip install -r mlx/requirements.txt
python mlx/opal_decision_mlx.py clip.mp4 "What is the person doing?" "cooking" "dancing" "none of these" --model Opal-decision-1-MLX-bf16

# NVIDIA GPU or CPU, with PyTorch
hf download Z3NN001/Opal-decision-1-bf16 --local-dir Opal-decision-1-bf16
pip install -r pytorch/requirements.txt
python pytorch/opal_decision.py clip.mp4 "What is the person doing?" "cooking" "dancing" "none of these" --model Opal-decision-1-bf16

# Windows, Linux or macOS, with llama.cpp 0.8.0 or later (tested on macOS so far)
hf download Z3NN001/Opal-decision-1-GGUF --local-dir Opal-decision-1-GGUF
pip install -r gguf/requirements.txt
python gguf/opal_decision_gguf.py clip.mp4 "What is the person doing?" "cooking" "dancing" "none of these" --model Opal-decision-1-GGUF
```

From Python, with the PyTorch version (the other two work the same way):

```python
import sys; sys.path.insert(0, "Opal-decision-1-bf16")
from opal_decision import OpalDecision
m = OpalDecision()

m.decide("clip.mp4", {
    "place":  {"type": "choice", "instructions": "Where are they?", "criteria": ["in a park", "in a kitchen", "in a shop", "none of these"]},
    "effort": {"type": "score",  "instructions": "How much effort?", "criteria": ["no effort", "light effort", "moderate effort", "hard effort", "maximum effort"]},
})
# {"answers": {"place":  {"type": "choice", "answer": "in a park", "probability": 0.99, "probs": {...}},
#              "effort": {"type": "score", "answer": "light effort", "level": 1, "probability": 0.7, "probs": {...}}}, "ms": ...}
```

`media` can be the path of a video or an image, a PIL image, or a list of PIL frames. From a video it looks at 4 frames,
spread along the clip.

### Find the moment in a long video

```python
question = {"hand": {"type": "choice", "instructions": "What is the person holding in their hand?",
                     "criteria": ["a phone", "a cup", "a book", "none of these"]}}
for start in range(0, 920, 10):                                   # 10-second windows
    r = m.decide("long.mp4", question, start=start)["answers"]["hand"]
    if r["answer"] == "a phone" and r["probability"] > 0.6: print(start, r["probability"])
# 570 0.89 · 580 0.92 · 590 0.90 · 600 0.90 · 610 0.88            the phone is on screen from 9:33 to 10:11
```

### Tips

- Write short, clear options, and add "none of these" when the answer may be missing.
- Write the question and the options in the same language.
- For something very brief, use a shorter clip or window.

## Intended use and limitations

Made for sorting, tagging, searching and routing videos and photos, and as the eyes of an app or an agent.

- It looks at 4 frames, so it can miss a quick gesture. Counting more than two or three people and telling what happened
  first are harder for it.
- A caption on the screen can change the answer.
- Do not use its ratings as a safety system, and please do not use it to identify or monitor people.

## Training data

17,330 video clips from [Kinetics-700](https://github.com/cvdfoundation/kinetics-dataset) and 8,528 photos from
[A-OKVQA](https://github.com/allenai/aokvqa).

## License

Apache 2.0. Built on [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) by Google and
[embeddinggemma-2-multimodal-typed-decision](https://huggingface.co/Danny-Dasilva/embeddinggemma-2-multimodal-typed-decision)
by Danny Dasilva (see `NOTICE`). Independent work, not made or endorsed by them. Gemma is a trademark of Google LLC.
