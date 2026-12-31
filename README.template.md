# X-ray bag screening, end to end

A computer vision system that finds threats in baggage X-rays. It learns from **{{n_train}} bags from 7 public datasets**, and covers the whole path: data, training, testing, explaining, serving.

![Results on bags from six scanners](assets/six_scanners.jpg)

## Main result

Version 1 learned from one scanner and failed on the others. Version 2 learned from six, with a tiny model. Version 3 fixes the mistakes of version 2 and uses a bigger model.

![Before and after](assets/before_after.png)

{{main_table}}

- {{n_test}} test bags. No bag number and no scan block is in both training and test. The bags of the six older scanners are the same in every version. A checksum proves it.
- {{leak_note}}
- mAP@50 is scored per scanner, on the classes that its dataset labels, then averaged over the six older scanners. PIXray is new, so it stands alone.

{{models_table}}

## What was wrong in version 2, and what I changed

| Problem | Fix |
|---|---|
| The bigger model was lost when the free Colab GPU stopped | Trained again on Kaggle. A rehearsal checks every step first, and every result is saved |
| Pictures were shrunk first and cut to the bag after that, so small items lost detail | Cut to the bag first, then shrink. Bags are now up to 704 px |
| Only a part of the free training bags was used | {{n_train}} bags, not 52,972. New dataset: PIXray |
| Clean bags did not teach the model anything about false alarms | {{n_clean}} clean training bags. On a clean bag, every threat box counts as wrong, also for classes that the dataset does not label |
| False alarms of unlabelled classes were not counted, so the number looked too good | Fixed in the test. They count now |
| **Ghosts.** The model drew bullets and lighters that were not there, on scanners whose datasets never label them. No score showed it, because there are no labels to compare with. I saw it only when I looked at the pictures | A small penalty for such boxes in the loss, and a new test that counts them. See "Ghosts" below |
| The test of Stable Diffusion never finished | Finished, with five seeds. See below |

{{fix_effect}}

## What is inside

| Topic | What I did | Result |
|---|---|---|
| Object detection | YOLO11 with my own training loop, 20 classes, 7 datasets | {{r_det}} |
| Partial labels | Datasets label different items. The loss knows what each one labels | {{r_partial}} |
| Synthetic data | Threats multiplied into bags, like real X-rays do | {{r_physics}} |
| Diffusion | My own small latent diffusion model from scratch, and Stable Diffusion with LoRA and ControlNet. Both draw new guns and bullets | {{r_diffusion}} |
| Other detectors | RT-DETR and Faster R-CNN, tested in the study below | {{r_family}} |
| Segmentation | Small U-Net draws the exact outline | {{r_seg}} |
| Two-view fusion | Joins two pictures of the same bag | {{r_views}} |
| Open vocabulary | OWLv2 finds batons and handcuffs from words, no training | {{r_ov}} |
| Calibration | Scores that mean what they say | {{r_cal}} |
| Explainability | GradCAM, checked with two tests | {{r_explain}} |
| Robustness | 7 kinds of picture damage, 3 strengths | {{r_robust}} |
| Unknown scanner check | Warns when a picture looks like no known scanner | {{r_drift}} |
| Compression | INT8 for CPU and browser | {{r_int8}} |
| Serving | FastAPI, Gradio, Docker, a page that runs in the browser, feedback log | {{r_speed}} |

## Seven datasets, different labels

HiXray labels phones. Bags from the other scanners also hold phones, but nobody labelled them. A normal loss would teach the model that those phones are "nothing". My loss asks first what the dataset labels:

| The class is | Penalty for a box with no label |
|---|---|
| labelled in this dataset | full |
| a threat, and the bag is known to be clean | full |
| a threat that this dataset never labels (rare, so the box is almost always wrong) | small (0.25) |
| an everyday item that this dataset never labels (often really there) | none |

{{partial_note}}

![Phones and laptops found on scanners that never labelled them](assets/unlabelled.jpg)

### Ghosts

{{ghost_note}}

{{ghost_table}}

{{ghost_end}}

## Study: 50 guns are not enough. What helps?

Guns and bullets are rare. Here the detector gets only 50 real training pictures of each. Which extra data helps most?

![Sticker paste and physics paste](assets/blend.png)

![New guns and bullets, drawn by the diffusion model](assets/diffusion.jpg)

{{arms_table}}

- {{study_n}} test bags. Rare recall = guns and bullets found when we allow 1 false box per 10 bags.
- Mean of 3 seeds, ± standard deviation. Same training steps for every row.
{{study_notes}}

**How the diffusion model works here:** it draws the item, physics puts it in the bag. So it can be small ({{dif_m}} million weights) and it trains in about 45 minutes on 2 CPU cores. It has an autoencoder and a transformer, like Stable Diffusion. It learns only from the 50 training guns and 50 training bullets, plus the common items. The new bullets look right. The new guns are softer than real ones.

**Are the new items just copies?** {{dif_copy}}

### The big one: Stable Diffusion with LoRA and ControlNet

Same question, now with a big model on a GPU. LoRA teaches it the X-ray look. ControlNet tells it where to draw. It made {{sd_n}} new pictures.

![Drawn by Stable Diffusion, and real ones](assets/stable_diffusion_sample.jpg)

{{sd_table}}

{{sd_note}}

## Triage

Each bag gets one of three answers. The limits are set on validation bags, never on test bags.

{{triage_table}}

{{triage_note}}

## Where it fails

{{error_table}}

{{error_notes}}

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

1. **DvXray** takes two pictures of each bag. The public split puts them on different sides for {{leak_dv}} bags. I split by bag.
2. **SIXray** (the common YOLO copy) scans the same bag many times in a row, then splits at random. I split by blocks of 25 scans.
3. **PIDray** has the same problem with a random split: 98% of test bags would have a neighbour in training.

With leaks, scores look better and mean less.

**A last check on the finished model.** The new score was so much higher that I did not trust it at first. So `scripts/leak_check.py` looks for the most similar training bag of every test bag. {{leak_table}}

## What is still open

- This is a research demo. It is **not** tested or approved for real screening.
- {{limit_miss}}
- A box of a class that a dataset does not label is not counted in mAP, because nobody can say if it is right. {{ghost_limit}}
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
