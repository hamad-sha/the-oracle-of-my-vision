# The Oracle of My Vision

A personal research project on how well a machine can learn one person's taste in photographs: mine.

**Status:** finished. The paper, *The Oracle of My Vision: Can AI Learn One Photographer's Taste?* (Revision 1, 3 December 2026), is in [`paper/`](paper/). A live demo runs from my own machine.

---

## Origin Story

As an avid photographer, I have lots of friends and family asking me for my thoughts on the new photo they've captured, clearly expressing value for my take.

So, while waiting for the dentist in the patient chair one day, the idea of an LLM to tell someone exactly what I would find good in the photo (maybe with critique or suggestions) originated in my head, which after much thought and consideration, became a research project.

Instead of a full-blown LLM, I found it more robust to use vision transformers to see how far I can go with having an AI that can *"mimic my taste"* in photographs — so my loved ones can finally stop spamming me on my socials!

---

## How it works

1. **Photos:** 500 photos drawn at random from the AVA dataset, in two rounds (a 200-photo pilot, then 300 more).
   Added borders, watermarks and banners were cropped off, or the photo was replaced when cropping couldn't fix it.
2. **My choices:** I was shown two photos at a time and picked the one I liked more, about 3,000 times.
3. **Scores:** a Bradley-Terry model turns those choices into one preference score per photo.
4. **Model:** each photo goes through CLIP ViT-B/32 (frozen, not fine-tuned) to get a 512-number embedding,
   and a ridge regression learns to predict my score from it.
5. **Result:** on photos it never saw, the model ranks them in line with me at Spearman ρ = 0.454 (95% range 0.388–0.527) and picks the same photo as me 66.4% of the time. A coin flip gets 50%, and I agree with my own earlier choices 85% of the time.
6. **Personal or general?** The AVA crowd's average rating predicts me at ρ 0.385. With the part of my taste shared with the crowd set aside, the model still predicts what is left (partial ρ 0.366), so part of what it learned is personal to me.

---

## What's in here

| Folder | What it holds |
| --- | --- |
| `pipeline/` | the pilot 200: records of where each photo came from, what was cropped or removed and why |
| `pipeline_500/` | the full 500: the same records, plus `results/core data/comparisons.jsonl` (every choice I made, append-only) |
| `pipeline_500/scripts/evaluation/` | scoring, cross-validation, every test in the paper, and the later checks (close calls, leave-one-out, aspect ratio, letterbox) |
| `pipeline_500/results/tests/` | the results behind every number in the paper |
| `paper/` | the paper as a PDF |

**No photos are included.** AVA images are copyrighted, so they are left out on purpose. To rebuild the image
folders, download the AVA dataset and use the file names in the `rename_map.csv` files.

---

## Technical Stack

* **Language:** Python
* **Deep learning:** PyTorch (CUDA on an RTX 5080)
* **Vision backbone:** CLIP ViT-B/32 via Hugging Face Transformers
* **Preference scores:** Bradley-Terry (`choix`)
* **Prediction:** ridge regression with 5-fold cross-validation (`scikit-learn`)

---

## Credits

* **Research design, data collection and every judgement:** me.
* **Code:** written with AI assistance (Claude; early setup with Gemini), directed, reviewed and tested by me.
* **Paper:** Claude was also used during the technical analysis and to help write and edit the text; I directed the work and reviewed, revised and approved every part. The interpretation is my own.
