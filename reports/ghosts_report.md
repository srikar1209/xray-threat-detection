# Ghosts report

The model drew threats that were not there, and no score showed it.

## Partial labels

HiXray labels phones. Bags from the other scanners also hold phones, but nobody labeled them. A normal loss would teach the model that those phones are "nothing". My loss asks first what the dataset labels:

| The class is | Penalty for a box with no label |
|---|---|
| labeled in this dataset | full |
| a threat, and the bag is known to be clean | full |
| a threat that this dataset never labels (rare, so the box is almost always wrong) | small (0.25) |
| an everyday item that this dataset never labels (often really there) | none |

I trained the version 2 model twice, with and without this loss (3,000 steps, 320 px, one run each). On labeled items the score is about the same: mAP@50 42.5% with it, 43.6% without it. The difference is in everyday items that nobody labeled: **4,221** boxes with it, 235 without it. The model without it has learned to stay silent.

Are such finds right? There are no labels to check. So I looked at 30 random phones and laptops found by version 3: 25 are clearly right, and I am not sure about 5.

<a href="../images/unlabelled.jpg"><img src="../images/unlabelled.jpg" width="700" alt="Phones and laptops found on scanners that never labeled them"></a>

## Ghosts

A ghost is a sure box (50% or more) for a threat that the scanner's dataset never labels. The first version 3 drew one in **80.2%** of the bags from SIXray, OPIXray and CLCXray. Version 2 had the same problem: 21.8%.

**Why?** I paste threats into bags to make training pictures. A pasted lighter tells the model "yes, a lighter". But with the penalty off, nothing ever told it "no lighter here". So it learned to say yes everywhere.

| Model | SIXray bags with a ghost | OPIXray | CLCXray | Mean | Hidden threats found |
|---|---|---|---|---|---|
| Version 2 | 31.7% | 4.6% | 29.0% | 21.8% | 47% |
| Version 3, before the fix | 96.8% | 70.0% | 73.7% | 80.2% | 93% |
| **Version 3** | 2.4% | 0.8% | 2.8% | 2.0% | 80% |
| Version 3, small model | 3.6% | 1.2% | 2.1% | 2.3% | 71% |

**Hidden threats** check that the model did not just go silent: 450 test bags, each with one real threat pasted in, cut out of a test scan of another dataset. Version 3 finds fewer of them than before the fix, because before it said yes to everything. Lighters are the weak spot: only 45% of the hidden ones are found.

The fix is a short extra training (28,800 pictures, 74 minutes on a CPU), only for the layers that name the items. The boxes do not change.

## Clean bags

On a bag that is known to be clean, every threat box is wrong, also for classes that the dataset does not label. To see what this rule does alone, I trained two small test models, one run each. The score stays the same: mAP@50 41.4% with it, 41.1% without it.

| On 1,353 clean test bags | Without the rule | With the rule |
|---|---|---|
| False boxes per 100 bags, classes nobody labeled | 7.8 | **2.7** |
| False boxes per 100 bags, labeled classes | 14.3 | **12.2** |

## Run it again

```bash
python scripts/check_ghosts.py v3=runs/v3/s640_fix      # ghosts and hidden threats
python scripts/check_unlabelled.py runs/v3/s640_fix     # everyday items nobody labeled
python scripts/check_clean_rule.py                      # the clean-bag rule alone
```
