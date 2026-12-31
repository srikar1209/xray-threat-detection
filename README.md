# X-ray bag screening, end to end

A computer vision system that finds threats in baggage X-rays. It learns from **91,068 bags from 7 public datasets**, and covers the whole path: data, training, testing, explaining, serving.

![Results on bags from six scanners](assets/six_scanners.jpg)

## Main result

Version 1 learned from one scanner and failed on the others. Version 2 learned from six, with a tiny model. Version 3 fixes the mistakes of version 2 and uses a bigger model.

![Before and after](assets/before_after.png)

| Test bags from | Version 1* | Version 2* | Version 3* | Version 3, all its classes | + three looks |
|---|---|---|---|---|---|
| PIDray | 77% | 79% | 96% | 97% | 97% |
| SIXray | 11% | 50% | 80% | 80% | 83% |
| OPIXray | 5% | 70% | 94% | 94% | 95% |
| CLCXray | 26% | 80% | 90% | 92% | 92% |
| DvXray | 10% | 49% | 92% | 93% | 94% |
| HiXray | 16% | 40% | 55% | 77% | 80% |
| **Mean** | **24%** | **61%** | **85%** | **89%** | **90%** |
| PIXray (new) |  |  |  | 98% | 98% |

\* Only the items that version 1 knows, so the comparison is fair.

- 9,764 test bags. No bag number and no scan block is in both training and test. The bags of the six older scanners are the same in every version. A checksum proves it.
- A few bags were scanned twice under different numbers. 100 test bags could be such a second scan of a training bag. Without them the score is the same: 88.8% with them, 88.7% without.
- mAP@50 is scored per scanner, on the classes that its dataset labels, then averaged over the six older scanners. PIXray is new, so it stands alone.

| Model | For | mAP@50, three looks | Size | One look, 2 CPU cores |
|---|---|---|---|---|
| YOLO11s, 640 px | the API and the demo app | **90.1%** | 38 MB | 170 ms |
| YOLO11n, 512 px | the browser page | 86.5% | 3.1 MB (INT8) | 34 ms |

I also trained a bigger one (YOLO11m, 640 px, same time). It got only 86.5%. It was still behind when the time was over, and its learning rate was probably too high. The choice was made on the validation bags.

## What was wrong in version 2, and what I changed

| Problem | Fix |
|---|---|
| The bigger model was lost when the free Colab GPU stopped | Trained again on Kaggle. A rehearsal checks every step first, and every result is saved |
| Pictures were shrunk first and cut to the bag after that, so small items lost detail | Cut to the bag first, then shrink. Bags are now up to 704 px |
| Only a part of the free training bags was used | 91,068 bags, not 52,972. New dataset: PIXray |
| Clean bags did not teach the model anything about false alarms | 16,952 clean training bags. On a clean bag, every threat box counts as wrong, also for classes that the dataset does not label |
| False alarms of unlabelled classes were not counted, so the number looked too good | Fixed in the test. They count now |
| **Ghosts.** The model drew bullets and lighters that were not there, on scanners whose datasets never label them. No score showed it, because there are no labels to compare with. I saw it only when I looked at the pictures | A small penalty for such boxes in the loss, and a new test that counts them. See "Ghosts" below |
| The test of Stable Diffusion never finished | Finished, with five seeds. See below |

**What did each part bring?** (mAP@50 on all classes, one look, six scanners)

- The same kind of small model, with the new data and the fixes: 66.8% → 84.7%.
- Then a bigger model: → **88.8%**.
- The clean-bag rule alone (two small test models, one run each): false threat boxes of unlabelled classes on clean bags 7.8 → 2.7 per 100 bags. The mAP stays the same.

## What is inside

| Topic | What I did | Result |
|---|---|---|
| Object detection | YOLO11 with my own training loop, 20 classes, 7 datasets | mAP@50 24% → 61% → **85%** over six scanners |
| Partial labels | Datasets label different items. The loss knows what each one labels | Same mAP on labelled items, but it also reports phones and other everyday items that nobody labelled: 235 → **4,221** boxes |
| Synthetic data | Threats multiplied into bags, like real X-rays do | Rare threats found: 54% → **60%** |
| Diffusion | My own small latent diffusion model from scratch, and Stable Diffusion with LoRA and ControlNet. Both draw new guns and bullets | Rare threats found: 44%. Stable Diffusion, in its own test: 45% (physics paste there: 58%). **Both worse than physics paste**, so I use neither |
| Other detectors | RT-DETR and Faster R-CNN, tested in the study below | mAP@50: YOLO11n 76%, RT-DETR 66%, Faster R-CNN 59%. The last two got less training |
| Segmentation | Small U-Net draws the exact outline | Mean IoU **88%** (whole box: 38%, threshold: 46%) |
| Two-view fusion | Joins two pictures of the same bag | Clean bags stopped (at 90% of threats found): 7% → **1%** |
| Open vocabulary | OWLv2 finds batons and handcuffs from words, no training | Found in its best 5 boxes: baton 82%, handcuffs 93% |
| Calibration | Scores that mean what they say | Calibration error 0.081 → **0.017** |
| Explainability | GradCAM, checked with two tests | Hottest point is on the item in **94%** of bags (random: 10%) |
| Robustness | 7 kinds of picture damage, 3 strengths | Keeps 89% of its score on average |
| Unknown scanner check | Warns when a picture looks like no known scanner | Notices scanners that look different (SIXray and CLCXray), misses similar ones. False warnings 1.4% |
| Compression | INT8 for CPU and browser | Browser model 10.5 MB → **3.1 MB**, mAP@50 84.2% → 84.3%. The main model loses 3 points as INT8, so it stays in full precision |
| Serving | FastAPI, Gradio, Docker, a page that runs in the browser, feedback log | 0.6 s per bag for everything (three looks, outlines) on 2 CPU cores, no GPU |

## Seven datasets, different labels

HiXray labels phones. Bags from the other scanners also hold phones, but nobody labelled them. A normal loss would teach the model that those phones are "nothing". My loss asks first what the dataset labels:

| The class is | Penalty for a box with no label |
|---|---|
| labelled in this dataset | full |
| a threat, and the bag is known to be clean | full |
| a threat that this dataset never labels (rare, so the box is almost always wrong) | small (0.25) |
| an everyday item that this dataset never labels (often really there) | none |

I trained the version 2 model twice, with and without this loss (3,000 steps, 320 px, one run each). On labelled items the score is about the same: mAP@50 42.5% with it and 43.6% without it. The difference is in everyday items that a dataset never labelled: 4,221 boxes with it, 235 without it. The model without it has learned to stay silent.

Are such finds right? There are no labels to check, so I looked at 30 random phones and laptops found by version 3: 25 are clearly right and I am not sure about 5.

![Phones and laptops found on scanners that never labelled them](assets/unlabelled.jpg)

### Ghosts

A ghost is a confident threat box (50% or more) of a class that the scanner's dataset never labels. The first version 3 drew one in 80.2% of the bags from SIXray, OPIXray and CLCXray. Version 2 had the same problem: 21.8%.

**Why?** I paste threats into bags to make training data. A pasted lighter tells the model "yes, a lighter". But with the penalty off, nothing ever told it "no lighter here". So it learned to say yes everywhere.

| Model | Bags with a ghost: SIXray | OPIXray | CLCXray | Hidden threats found |
|---|---|---|---|---|
| Version 2 | 31.7% | 4.6% | 29.0% | 47% |
| Version 3, before the fix | 96.8% | 70.0% | 73.7% | 93% |
| **Version 3** | 2.4% | 0.8% | 2.8% | 80% |
| **Version 3, small** | 3.6% | 1.2% | 2.1% | 71% |

"Hidden threats" checks that the model did not just go silent: 450 test bags, each with one real threat pasted in, cut out of a test scan of another dataset. It finds fewer than before the fix, because then it said yes to everything. Lighters are the weak spot: only 45% of the hidden ones are found.

The fix is a short extra training on a CPU (28,800 pictures, 74 minutes), only for the layers that name the items. The boxes do not change.

## Study: 50 guns are not enough. What helps?

Guns and bullets are rare. Here the detector gets only 50 real training pictures of each. Which extra data helps most?

![Sticker paste and physics paste](assets/blend.png)

![New guns and bullets, drawn by the diffusion model](assets/diffusion.jpg)

| Training data | Rare recall | Rare AP@50 | mAP@50 (10 classes) |
|---|---|---|---|
| Real only | 39.1% ± 4.5 | 60.5% ± 2.1 | 72.8% ± 1.2 |
| Real, rare pictures repeated | 53.7% ± 2.7 | 70.2% ± 1.5 | 74.1% ± 1.6 |
| Real + sticker paste | 54.6% ± 5.3 | 71.8% ± 2.7 | 73.4% ± 1.3 |
| Real + physics paste | 59.5% ± 4.1 | 76.9% ± 0.8 | 75.6% ± 0.4 |
| Real + diffusion items | 43.8% ± 9.3 | 67.8% ± 1.8 | 72.1% ± 1.1 |

- 1,426 test bags. Rare recall = guns and bullets found when we allow 1 false box per 10 bags.
- Mean of 3 seeds, ± standard deviation. Same training steps for every row.
- **Physics paste against only repeating the same pictures:** +5.8 points (95% interval +3.6 to +8.2). Against sticker paste: +4.9 points (95% interval +3.0 to +6.9).
- **Diffusion against repeating:** -9.9 points (95% interval -12.3 to -7.6).
- **Diffusion against physics paste:** -15.7 points (95% interval -18.2 to -13.3).

**How the diffusion model works here:** it draws the item, physics puts it in the bag. So it can be small (4.62 million weights) and it trains in about 45 minutes on 2 CPU cores. It has an autoencoder and a transformer, like Stable Diffusion. It learns only from the 50 training guns and 50 training bullets, plus the common items. The new bullets look right. The new guns are softer than real ones.

**Are the new items just copies?** I compare each new item with its closest training item (1 = same picture). Guns: 0.82 for new ones, 0.94 for real ones that the model never saw. Bullets: 0.90 for new ones, 0.96 for real ones that the model never saw.

### The big one: Stable Diffusion with LoRA and ControlNet

Same question, now with a big model on a GPU. LoRA teaches it the X-ray look. ControlNet tells it where to draw. It made 300 new pictures.

![Drawn by Stable Diffusion, and real ones](assets/stable_diffusion_sample.jpg)

| Training data | Rare recall | Rare AP@50 | mAP@50 (10 classes) |
|---|---|---|---|
| Real, rare pictures repeated | 53.6% ± 1.8 | 72.4% ± 1.7 | 74.1% ± 1.4 |
| Real + physics paste | 58.3% ± 2.2 | 73.7% ± 0.8 | 75.0% ± 1.0 |
| Real + Stable Diffusion | 44.8% ± 2.0 | 64.1% ± 1.0 | 72.5% ± 1.5 |
| Real + physics + Stable Diffusion | 56.8% ± 3.6 | 72.9% ± 2.4 | 74.0% ± 1.1 |

- Mean of 5 seeds. Same detector in every row, 1,440 to 1,500 steps. Do not compare these numbers with the table above: this test ran on a GPU with other settings.
- **Stable Diffusion against only repeating:** -8.8 points (95% interval -10.8 to -6.7).
- **Stable Diffusion against physics paste:** -13.5 points (95% interval -15.5 to -11.7).
- **Both together against physics paste alone:** -1.5 points (95% interval -3.0 to -0.1).
- **Why?** Bullets suffer most: 18% found, against 31% with only real ones. In the pictures that I looked at, the drawn guns are good, but most drawn bullets are plain black. Real bullets have a lighter middle. So the detector learns a wrong look.

## Triage

Each bag gets one of three answers. The limits are set on validation bags, never on test bags.

|  | Clear | Review by a person | Alarm |
|---|---|---|---|
| Test bags with a threat (5,629) | 0.9% | 9.5% | 89.6% |
| Clean test bags (1,353) | 80.2% | 17.7% | 2.1% |

Worst scanner: DvXray, where 1.4% of bags with a threat are cleared. HiXray stands apart: its only threat is a plastic lighter. There are only 37 such test bags, and 35% of them are cleared. In 97% of the bags with a threat, a box sits on the real item. In the rest, the bag is stopped for another reason or cleared.

## Where it fails

| What happened to 14,288 real items | Share |
|---|---|
| Found | 91.4% |
| Missed completely | 3.3% |
| Seen, but the score is too low | 2.8% |
| Found, but the box is loose | 1.6% |
| Found, but wrong name | 0.9% |

- Size matters: the model finds 83% of small items and 97% of large ones.
- Most common mix-ups: sprayer called liquid (24), powerbank called phone (15), wrench called pliers (9).
- Weakest: lighter on HiXray (27%), cosmetic on HiXray (60%), scissors on SIXray (66%).
- Score limit here: 0.25.

![Three missed threats](assets/misses.jpg)

![Robustness](assets/robustness.png)

**The model looks at the right place.** Left: bag. Right: GradCAM heat map.

![GradCAM](assets/gradcam.jpg)

## Try it

![The demo in the browser](assets/demo.png)

```bash
pip install -r requirements-serve.txt
python app/gradio_app.py                 # web page on http://127.0.0.1:7860
uvicorn api.main:app --port 8000         # API, docs on http://127.0.0.1:8000/docs
python -m http.server 9000 -d web        # detector inside your browser: http://127.0.0.1:9000
docker build -t xray . && docker run -p 8000:8000 xray
```

## Run everything again

```bash
pip install -r requirements.txt
./scripts/run_all.sh                     # data (30 GB download), training, all tests and pictures
python -m pytest
```

Training needs a GPU. `notebooks/kaggle_train.ipynb` does all of it on two free Kaggle GPUs: data, a short rehearsal, two models at the same time, scores, one zip.

The two models in this repo were trained there **before** I found the ghosts, so they got a short extra training after it (`scripts/run_all.sh`, step 2). A new run has the fix from the start. I have not tested a full new run.

## Three data leaks I found and fixed

1. **DvXray** takes two pictures of each bag. The public split puts them on different sides for 3,133 bags. I split by bag.
2. **SIXray** (the common YOLO copy) scans the same bag many times in a row, then splits at random. I split by blocks of 25 scans.
3. **PIDray** has the same problem with a random split: 98% of test bags would have a neighbour in training.

With leaks, scores look better and mean less.

**A last check on the finished model.** The new score was so much higher that I did not trust it at first. So `scripts/leak_check.py` looks for the most similar training bag of every test bag. 

| Test bags (a third of each scanner) | Bags | mAP@50 |
|---|---|---|
| Least like the training bags | 3,256 | 89.1% |
| In the middle | 3,255 | 89.8% |
| Most like the training bags | 3,253 | 85.7% |

## What is still open

- This is a research demo. It is **not** tested or approved for real screening.
- 0.9% of test bags with a threat are cleared, and 18% of clean bags still need a person. A real checkpoint needs much better.
- A box of a class that a dataset does not label is not counted in mAP, because nobody can say if it is right. So I count ghosts in their own test: 2.0% of the bags from the three scanners without clean test bags still have one.
- Bullets and handcuffs exist in one dataset only, so I cannot say how well they work on other scanners.
- Outlines are trained and measured on PIDray and PIXray. On the other scanners I can show them but not measure them.
- The study with 50 guns uses one dataset, where most guns look like the same revolver.
- A new scanner that looks very different needs new training data. The service warns about it.

## Files

| Path | What it does |
|---|---|
| `xray_threat/prepare.py`, `multi_data.py`, `taxonomy.py`, `bagcrop.py` | seven datasets, one label list, honest splits, cut to the bag |
| `xray_threat/loader.py`, `train.py`, `gpu/` | augmentation, training loop, partial-label loss, clean-bag rule, the Kaggle job |
| `scripts/ghosts.py`, `scripts/leak_check.py`, `scripts/clean_rule.py` | checks for problems that mAP cannot show |
| `xray_threat/evaluate_multi.py`, `before_after.py`, `metrics.py` | scores |
| `xray_threat/synth.py`, `item_diffusion.py`, `diffusion.py` | physics paste, my small diffusion model, Stable Diffusion (GPU) |
| `xray_threat/segment.py`, `bags.py`, `openvocab.py` | outlines, two views, new items from words |
| `xray_threat/calibrate_multi.py`, `explain.py`, `robustness.py`, `errors.py`, `drift.py` | trust and failure analysis |
| `models/` | the trained models, ready to use (`.onnx`) and to train further (`.pt`) |
| `xray_threat/compress.py`, `inspector.py`, `api/`, `app/`, `web/` | ONNX, INT8, live system |
| `xray_threat/data.py`, `train_yolo.py`, `evaluate.py`, `second_look.py` | the study with 50 guns |

All numbers in this file come from `results/*.json` through `scripts/update_readme.py`.

## Data and license

PIDray (Wang et al., ICCV 2021), SIXray (Miao et al., CVPR 2019), OPIXray (Wei et al., ACM MM 2020), CLCXray (Zhao et al., IEEE TIFS 2022), DvXray (Ma et al., IEEE TIFS 2024), HiXray (Tao et al., ICCV 2021), PIXray (Ma et al., IEEE TMM 2022). Five of them come through the [MIRO X-ray collection](https://huggingface.co/datasets/FrenchCastle/xray-baggages-customs). All are for **academic, non-commercial use only**. This repo holds only a few example pictures. The trained models come from this data, so please use them for research only.

Code: AGPL-3.0, because it uses Ultralytics YOLO, which has that license.
