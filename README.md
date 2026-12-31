# X-Ray Threat Detection

Finds guns, knives and other threats in baggage X-rays, and helps decide which bags a person should open. Built by [Srikar Setty](https://github.com/srikar1209), MS student in Data Analytics and Computational Social Science at UMass Amherst.

**Live demo:** [srikar1209.github.io/xray-threat-detection](https://srikar1209.github.io/xray-threat-detection/) (runs the small model in your browser, about 18 MB to load)

**Project page:** [srikarsetty.us](https://srikarsetty.us)

## Motivation

A model can look great on one X-ray scanner and fail on the next one. My first version did: 77% on the scanner it learned from, and only 5% to 26% on five others. Every scanner has its own colors, and every public dataset labels different items.

I wanted one model that works on many scanners, with numbers I can trust. Then I kept going, because a checkpoint needs more than boxes. Is a score of 40% enough to stop a bag? What if the scanner is new? Did the model really look at the gun? And can the score look good while the model draws things that are not there? (It can. See [Ghosts](#ghosts).)

## Overview

You give it an X-ray of a bag. It marks threats and items to declare, draws their outline, and picks one of three answers: **clear, review or alarm**.

| Step | Question | How | Checked on |
|---|---|---|---|
| **Find** | What is in the bag, and where? | YOLO11 with my own training loop, 20 classes | 9,764 test bags, 7 datasets |
| **Outline** | What is its exact shape? | small U-Net | PIDray and PIXray |
| **Join** | What do two pictures of one bag say together? | two-view fusion | 1,200 DvXray bags |
| **Decide** | Clear, review or alarm? | calibrated scores, limits set on validation bags | 6,982 test bags |
| **Explain** | Did it look at the right place? | GradCAM, checked with two tests | 360 bags |
| **Warn** | Is this a scanner it has never seen? | picture statistics | one scanner hidden at a time |
| **Use** | Can people try it? | app, API, browser page, Docker | 900 bags through the live system |

This is a research demo. It is not tested or approved for real screening.

<a href="images/six_scanners.jpg"><img src="images/six_scanners.jpg" width="700" alt="Threats found on bags from six scanners"></a>

## Methodology

1. **Data:** 91,068 training bags from 7 public datasets, with one list of 20 items. Some public splits put the same bag in training and in test. I found and fixed three such leaks. See [`reports/data_report.md`](reports/data_report.md).
2. **Cut to the bag:** every picture is cut to the bag first and made smaller after that, so small items keep their detail.
3. **Partial labels:** HiXray labels phones, the other scanners do not. A normal training would teach the model that their phones are "nothing". Mine asks first what each dataset labels.
4. **Clean bags:** 16,952 training bags have no threat. On these, every threat box counts as wrong.
5. **Rare items:** guns and bullets are cut out and multiplied into other bags, the way X-rays pass through two objects in real life:

   <a href="images/blend.png"><img src="images/blend.png" width="500" alt="Sticker paste and physics paste"></a>

6. **Decision:** scores are calibrated, so 70% means right about 70% of the time. Two limits turn the score into clear, review or alarm.
7. **Small version:** a second model (3.1 MB) runs inside the browser. The picture never leaves the computer.

## Results

### Detection

mAP@50 is the usual score for detectors: 100% means every item found, with the right name, and no false boxes. The table compares the versions on 9,046 test bags and on the 10 items that version 1 knows. See [`reports/detection_report.md`](reports/detection_report.md).

| Bags from | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| PIDray | 77% | 79% | **96%** |
| SIXray | 11% | 50% | **80%** |
| OPIXray | 5% | 70% | **94%** |
| CLCXray | 26% | 80% | **90%** |
| DvXray | 10% | 49% | **92%** |
| HiXray | 16% | 40% | **55%** |
| **Mean** | **24%** | **61%** | **85%** |

On all the items that it knows, version 3 scores **90.1%**. PIXray, the seventh dataset, is new in version 3 and scores 98%.

<a href="images/before_after.png"><img src="images/before_after.png" width="600" alt="Version 1, 2 and 3 on six scanners"></a>

### Ghosts

A ghost is a sure box for a threat that is not there, on a scanner whose dataset never labels that threat. mAP cannot see it. I saw it only when I looked at the pictures. The fix is a small penalty in the training. See [`reports/ghosts_report.md`](reports/ghosts_report.md).

|  | Bags with a ghost | Hidden threats found |
|---|---|---|
| Version 2 | 21.8% | 47% |
| Version 3, before the fix | 80.2% | 93% |
| **Version 3** | **2.0%** | **80%** |
| Version 3, small model | 2.3% | 71% |

Hidden threats are real threats pasted into test bags. They show that the model did not just go silent.

### Rare items: what helps when there are only 50 guns?

The detector gets 50 real training pictures with guns and 50 with bullets. I ran two tests with different settings, so compare the numbers only inside a column. See [`reports/rare_items_report.md`](reports/rare_items_report.md).

| Guns and bullets found | Test 1: my small diffusion model | Test 2: Stable Diffusion |
|---|---|---|
| Real pictures only | 39% |  |
| Real pictures, rare ones repeated | 54% | 54% |
| Real + sticker paste | 55% |  |
| **Real + physics paste** | **60%** | **58%** |
| Real + pictures drawn by diffusion | 44% | 45% |

Simple physics beat both diffusion models. My small model draws blurry guns, and Stable Diffusion draws most bullets plain black. Real ones have more detail.

### Clear, review or alarm

See [`reports/triage_report.md`](reports/triage_report.md).

|  | Clear | Review by a person | Alarm |
|---|---|---|---|
| 5,629 bags with a threat | 0.9% | 9.5% | **89.6%** |
| 1,353 clean bags | **80.2%** | 17.7% | 2.1% |

### Other checks

See [`reports/checks_report.md`](reports/checks_report.md).

| Check | Result |
|---|---|
| Outlines: overlap with the real shape | **88%** (the whole box: 38%) |
| Clean bags stopped for nothing, one picture | 1.3% (first) or 12.0% (second) |
| Same, both pictures joined | **0.9%** |
| Honest scores: calibration error | 0.081 → **0.017** |
| GradCAM: hottest point is on the item | **94%** (random: 10%) |
| Noise, blur, darker picture, ...: score kept | **89%** on average |
| Model for the browser | 10.5 MB → **3.1 MB**, same score |
| New items from words only (OWLv2) | finds 82% of batons, 93% of handcuffs |

<a href="images/gradcam.jpg"><img src="images/gradcam.jpg" width="600" alt="GradCAM: the model looks at the item"></a>

## Limitations

- 0.9% of the bags with a threat are cleared, and 18% of the clean bags still need a person. A real checkpoint needs much better.
- Weakest items: lighter on HiXray (27%), cosmetic on HiXray (60%), scissors on SIXray (66%).
- Bullets and handcuffs come from one dataset only, so I cannot say how well they work on other scanners.
- Ghosts are rare now, not gone: 2.0% of the bags from the three scanners without clean test bags still have one.
- Outlines are measured on two datasets only.
- A very different scanner needs new training data. The app warns about it, but it misses new scanners that look like a known one.
- The two models were trained before I found the ghosts and got a short extra training after it. I have not tested a full new run.

Next step: test it on bags from a scanner that is in none of these datasets. What went wrong on the way, and how I fixed it, is in [`reports/review_notes.md`](reports/review_notes.md).

## Repository Structure

```
xray-threat-detection/
  data/                  download links; raw data is ignored by git
  docs/                  APP_GUIDE.md: the app, the API and the browser page
  images/                figures for the README and reports
  models/                trained models, ready to use (.onnx) and to train further (.pt)
  notebooks/             the three Kaggle GPU jobs
  reports/               one report per part, and the review notes
  results/               saved results, the source of all scores
  xray_threat/
    taxonomy.py          one list of 20 items for all datasets
    prepare.py           downloads and prepares the seven datasets
    datasets.py          reads each dataset, fair splits (version 2)
    bagcrop.py           cuts the picture to the bag
    synth.py             physics paste
    loader.py            training pictures and augmentation
    train.py             training loop, partial labels, clean bags, ghosts
    infer.py             fast prediction for all checks
    fusion.py            joins the boxes of several looks
    metrics.py           mAP and other scores, from scratch
    evaluate.py          scores per scanner
    before_after.py      version 1, 2 and 3 on the same bags
    segment.py           outlines (U-Net)
    bags.py              two pictures of one bag
    calibrate.py         honest scores, clear / review / alarm
    explain.py           GradCAM and its tests
    robustness.py        noise, blur and other damage
    drift.py             unknown scanner check
    errors.py            what it misses, and why
    compress.py          ONNX and INT8
    inspector.py         the full system, without PyTorch
    rare_items/          the study with 50 guns: physics, diffusion, other detectors
  scripts/               checks, figures, notebooks; run_all.sh runs everything
  tests/                 73 automated tests
  ui/                    the app, the API and the browser page
  requirements.txt       everything (training, tests, rebuilding results)
  ui/requirements.txt    only what the app needs
```

## Quick Start (Local)

The trained models are in the repo, so you don't need any data to try it. From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ui/requirements.txt
python ui/app.py
```

Open http://127.0.0.1:7860 and click one of the example bags. The app needs no GPU: 0.6 s per bag on 2 CPU cores.

Or run the small model inside your browser:

```bash
python -m http.server 9000 -d ui/web
```

Open http://127.0.0.1:9000.

<a href="https://srikar1209.github.io/xray-threat-detection/"><img src="images/demo.png" width="600" alt="The browser page"></a>

See [docs/APP_GUIDE.md](docs/APP_GUIDE.md) for the app, the API and the limits.

## Deployment

**Browser page:** [`pages.yml`](.github/workflows/pages.yml) puts `ui/web` online with GitHub Pages after every change. It is only files, so there is no server to pay for or to keep awake.

**API:** runs in Docker.

```bash
docker build -t xray .
docker run -p 8000:8000 xray
```

This starts the API. Its docs are at http://127.0.0.1:8000/docs.

## Reproducing the Results

This downloads about 30 GB (see [data/README.md](data/README.md)).

```bash
python -m pip install -r requirements.txt
./scripts/run_all.sh     # data, training, all checks and figures
pytest -q                # 73 tests
```

Training needs a GPU. [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) does it on two free Kaggle GPUs. `scripts/build_docs.py` fills the scores in this README and in the reports from `results/*.json`.

## References

- Wang et al. (2021), [PIDray](https://arxiv.org/abs/2108.07020)
- Miao et al. (2019), [SIXray](https://arxiv.org/abs/1901.00303)
- Wei et al. (2020), [OPIXray](https://arxiv.org/abs/2004.08656)
- Zhao et al. (2022), [CLCXray](https://ieeexplore.ieee.org/document/9722843)
- Ma et al. (2024), [DvXray](https://ui.adsabs.harvard.edu/abs/2024ITIF...19.3866M/abstract)
- Tao et al. (2021), [HiXray](https://arxiv.org/abs/2108.09917)
- Ma et al. (2022), PIXray, IEEE Transactions on Multimedia
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), the detector

Each report lists the methods it uses.

## License

The code is under [AGPL-3.0](LICENSE), because it uses Ultralytics YOLO, which has that license. The datasets belong to their authors and are for **academic, non-commercial use only**. The trained models come from this data, so please use them for research only.
