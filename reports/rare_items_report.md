# Rare items report

Guns and bullets are rare. Here the detector gets only 50 real training pictures of each. Which extra data helps most?

This study uses one dataset (PIDray), 10 classes and a small detector (YOLO11n).

## Four ways to get more guns

<a href="../images/blend.png"><img src="../images/blend.png" width="600" alt="Sticker paste and physics paste"></a>

- **Repeat:** show the same 50 pictures more often.
- **Sticker paste:** cut the item out and put it on top of another bag.
- **Physics paste:** multiply the item into the bag. X-rays get weaker with every object on their way, so two objects multiply (Beer-Lambert law).
- **Diffusion:** a small model draws new items, and physics paste puts them into the bag.

| Training data | Rare recall | Rare AP@50 | mAP@50 (10 classes) |
|---|---|---|---|
| Real only | 39.1% ± 4.5 | 60.5% ± 2.1 | 72.8% ± 1.2 |
| Real, rare pictures repeated | 53.7% ± 2.7 | 70.2% ± 1.5 | 74.1% ± 1.6 |
| Real + sticker paste | 54.6% ± 5.3 | 71.8% ± 2.7 | 73.4% ± 1.3 |
| **Real + physics paste** | **59.5% ± 4.1** | **76.9% ± 0.8** | **75.6% ± 0.4** |
| Real + diffusion items | 43.8% ± 9.3 | 67.8% ± 1.8 | 72.1% ± 1.1 |

- 1,426 test bags. Rare recall is the share of guns and bullets found when 1 false box per 10 bags is allowed.
- Mean of 3 seeds, ± standard deviation. Same training steps in every row.
- **Physics paste against repeating:** +5.8 points (95% interval +3.6 to +8.2). **Against sticker paste:** +4.9 points (95% interval +3.0 to +6.9).
- **Diffusion against repeating:** -9.9 points (95% interval -12.3 to -7.6).
- **Diffusion against physics paste:** -15.7 points (95% interval -18.2 to -13.3).

<a href="../images/rare_items.png"><img src="../images/rare_items.png" width="600" alt="Rare items found with each kind of training data"></a>

## My own diffusion model

<a href="../images/diffusion.jpg"><img src="../images/diffusion.jpg" width="600" alt="New guns and bullets, drawn by the diffusion model"></a>

It draws only the item, so it can be small: 4.62 million weights, about 45 minutes on 2 CPU cores. It has an autoencoder and a transformer, like Stable Diffusion. It learns from the 50 guns, the 50 bullets and the common items. The new bullets look right. The new guns do not: most of them are blurry and have lost their shape.

**Are the new items just copies?** I compare each new item with its closest training item (1 = same picture). Guns: 0.82 for new ones, 0.94 for real ones that the model never saw. Bullets: 0.90 for new ones, 0.96 for real ones that the model never saw. So the new items are not copies.

## Stable Diffusion with LoRA and ControlNet

Same question, now with a big model on a GPU. LoRA teaches it the X-ray look. ControlNet tells it where to draw. It made 300 new pictures.

<a href="../images/stable_diffusion_sample.jpg"><img src="../images/stable_diffusion_sample.jpg" width="600" alt="Drawn by Stable Diffusion, and real ones"></a>

| Training data | Rare recall | Rare AP@50 | mAP@50 (10 classes) |
|---|---|---|---|
| Real, rare pictures repeated | 53.6% ± 1.8 | 72.4% ± 1.7 | 74.1% ± 1.4 |
| **Real + physics paste** | **58.3% ± 2.2** | **73.7% ± 0.8** | **75.0% ± 1.0** |
| Real + Stable Diffusion | 44.8% ± 2.0 | 64.1% ± 1.0 | 72.5% ± 1.5 |
| Real + physics + Stable Diffusion | 56.8% ± 3.6 | 72.9% ± 2.4 | 74.0% ± 1.1 |

- Mean of 5 seeds. Same detector in every row, 1,440 to 1,500 steps. Do not compare these numbers with the first table: this test ran on a GPU with other settings.
- **Stable Diffusion against repeating:** -8.8 points (95% interval -10.8 to -6.7).
- **Stable Diffusion against physics paste:** -13.5 points (95% interval -15.5 to -11.7).
- **Both together against physics paste alone:** -1.5 points (95% interval -3.0 to -0.1).
- **Why?** Bullets suffer most: 18% found, against 31% with only real ones. In the pictures that I looked at, the drawn guns are good, but most drawn bullets are plain black. Real bullets have a lighter middle. So the detector learns a wrong look.

So I use neither diffusion model for the final detector. Physics paste is simpler and better.

## Other detectors

| Detector, trained with physics paste | Kind | mAP@50 |
|---|---|---|
| YOLO11n | one step | **76%** |
| RT-DETR | transformer | 66% |
| Faster R-CNN | two steps | 59% |

This is not a fair race: the last two got less training.

## New items from words

OWLv2 finds items from a text, without any training on X-rays. I asked it for two items that this study hides from the detector. In its best five boxes it finds 82% of the batons and 93% of the handcuffs (200 bags).

## Run it again

[`scripts/run_all.sh`](../scripts/run_all.sh), step 1. The Stable Diffusion part runs in [`notebooks/kaggle_stable_diffusion.ipynb`](../notebooks/kaggle_stable_diffusion.ipynb).

## References

- Hu et al. (2021), [LoRA](https://arxiv.org/abs/2106.09685)
- Zhang et al. (2023), [ControlNet](https://arxiv.org/abs/2302.05543)
- Minderer et al. (2023), [OWLv2](https://arxiv.org/abs/2306.09683)
