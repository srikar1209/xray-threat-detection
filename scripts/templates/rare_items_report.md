# Rare items report

Guns and bullets are rare. Here the detector gets only 50 real training pictures of each. Which extra data helps most?

This study uses one dataset (PIDray), 10 classes and a small detector (YOLO11n).

## Four ways to get more guns

<a href="../images/blend.png"><img src="../images/blend.png" width="600" alt="Sticker paste and physics paste"></a>

- **Repeat:** show the same 50 pictures more often.
- **Sticker paste:** cut the item out and put it on top of another bag.
- **Physics paste:** multiply the item into the bag. X-rays get weaker with every object on their way, so two objects multiply (Beer-Lambert law).
- **Diffusion:** a small model draws new items, and physics paste puts them into the bag.

{{arms_table}}

- {{study_n}} test bags. Rare recall is the share of guns and bullets found when 1 false box per 10 bags is allowed.
- Mean of 3 seeds, ± standard deviation. Same training steps in every row.
{{study_notes}}

<a href="../images/rare_items.png"><img src="../images/rare_items.png" width="600" alt="Rare items found with each kind of training data"></a>

## My own diffusion model

<a href="../images/diffusion.jpg"><img src="../images/diffusion.jpg" width="600" alt="New guns and bullets, drawn by the diffusion model"></a>

It draws only the item, so it can be small: {{dif_m}} million weights, about 45 minutes on 2 CPU cores. It has an autoencoder and a transformer, like Stable Diffusion. It learns from the 50 guns, the 50 bullets and the common items. The new bullets look right. The new guns do not: most of them are blurry and have lost their shape.

**Are the new items just copies?** {{dif_copy}}

## Stable Diffusion with LoRA and ControlNet

Same question, now with a big model on a GPU. LoRA teaches it the X-ray look. ControlNet tells it where to draw. It made {{sd_n}} new pictures.

<a href="../images/stable_diffusion_sample.jpg"><img src="../images/stable_diffusion_sample.jpg" width="600" alt="Drawn by Stable Diffusion, and real ones"></a>

{{sd_table}}

{{sd_note}}

So I use neither diffusion model for the final detector. Physics paste is simpler and better.

## Other detectors

{{family}}

## New items from words

OWLv2 finds items from a text, without any training on X-rays. I asked it for two items that this study hides from the detector. {{open_vocab}}

## Run it again

[`scripts/run_all.sh`](../scripts/run_all.sh), step 1. The Stable Diffusion part runs in [`notebooks/kaggle_stable_diffusion.ipynb`](../notebooks/kaggle_stable_diffusion.ipynb).

## References

- Hu et al. (2021), [LoRA](https://arxiv.org/abs/2106.09685)
- Zhang et al. (2023), [ControlNet](https://arxiv.org/abs/2302.05543)
- Minderer et al. (2023), [OWLv2](https://arxiv.org/abs/2306.09683)
