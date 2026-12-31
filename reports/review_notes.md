# Review notes

What went wrong in each version, how I found it, and what I changed.

## Version 1

Learned from one dataset (PIDray). It looked fine on its own test bags (77%) and failed on five other scanners (5% to 26%). The study with 50 guns comes from this version.

## Version 2

Learned from six datasets with a tiny model.

| Problem | Fix in version 3 |
|---|---|
| The bigger model was lost when the free Colab GPU stopped | Trained again on Kaggle. A rehearsal checks every step first, and every result is saved |
| Pictures were made smaller first and cut to the bag after that, so small items lost detail | Cut to the bag first. Bags are now up to 704 px |
| Only a part of the free training bags was used | 91,068 bags instead of 52,972, and a new dataset (PIXray) |
| Clean bags did not teach the model anything about false alarms | 16,952 clean training bags, where every threat box counts as wrong |
| False alarms of unlabeled classes were not counted, so the number looked too good | Fixed in the test. They count now |
| The test of Stable Diffusion never finished | Finished, with five seeds |

## Version 3

**Ghosts.** The first version 3 had a great score and still drew bullets and lighters that were not there. No number showed it. I found it when I looked at the pictures. The cause was one of my own fixes: with the penalty for unlabeled classes off, the pasted threats taught the model to say yes everywhere. Now there is a small penalty, and a test that counts ghosts. See the [ghosts report](ghosts_report.md).

**A bigger model was not better.** I also trained YOLO11m, 640 px for the same time. It got only 86.5%. It was still behind when the time was over, and its learning rate was probably too high. The choice was made on the validation bags.

**The browser page cut the bag one pixel off.** One OpenCV step was copied with a small mistake, and the score limit was different. Both are fixed. After that, the page and the Python code made the same decision for 117 of 120 bags.

**Speed.** The first speed numbers were measured while other jobs were running. I measured them again alone.

## Known small problems

- A few bags were scanned twice under different numbers. 100 test bags could be such a second scan of a training bag. Without them the score is the same: 88.8% with them, 88.7% without.
- The two models got their ghost fix as a short extra training (28,800 pictures, 74 minutes on a CPU). A new run has the fix from the start, but I have not tested a full new run.
- The clean-bag rule and the partial-label loss were each tested with one run, not several seeds.
- The study with 50 guns uses one dataset, where most guns look like the same revolver.
- The code that made the Stable Diffusion pictures (`scripts/gpu/sd_study/`) is kept as it ran on the GPU.
