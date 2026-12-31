# Detection report

What is in the bag, and where? Tested on 9,764 bags from seven datasets.

<a href="../images/before_after.png"><img src="../images/before_after.png" width="600" alt="Version 1, 2 and 3 on six scanners"></a>

## Score per scanner

| Bags from | Version 1* | Version 2* | Version 3* | Version 3, all its classes | Same, three looks |
|---|---|---|---|---|---|
| PIDray | 77% | 79% | 96% | 97% | 97% |
| SIXray | 11% | 50% | 80% | 80% | 83% |
| OPIXray | 5% | 70% | 94% | 94% | 95% |
| CLCXray | 26% | 80% | 90% | 92% | 92% |
| DvXray | 10% | 49% | 92% | 93% | 94% |
| HiXray | 16% | 40% | 55% | 77% | 80% |
| **Mean** | **24%** | **61%** | **85%** | **88.8%** | **90.1%** |
| PIXray |  |  |  | 98% | 98% |

\* Only the 10 items that version 1 knows, so the comparison is fair.

- mAP@50 is scored per scanner, on the classes that its dataset labels, then averaged over the six older scanners. PIXray is new in version 3, so it stands alone.
- No bag number and no scan block is in both training and test. The test bags of the six older scanners are the same in every version. A checksum proves it.
- "Three looks" means: the model sees the bag as it is, flipped left to right, and flipped upside down. The boxes are joined.

## What did each part bring?

mAP@50 on all classes, one look, six scanners.

- The same kind of small model, with the new data and the fixes: 66.8% → 84.7%.
- Then a bigger model: → **88.8%**.
- Then three looks at each bag: → **90.1%**.

## The two models

| Model | Used by | mAP@50, three looks | Size | One look, 2 CPU cores |
|---|---|---|---|---|
| YOLO11s, 640 px | the app and the API | **90.1%** | 38 MB | 170 ms |
| YOLO11n, 512 px | the browser page | 86.5% | 3.1 MB (INT8) | 34 ms |

I also trained YOLO11m, 640 px for the same time. It got only 86.5%. It was still behind when the time was over, and its learning rate was probably too high. The choice was made on the validation bags.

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
- Weakest items (AP@50): lighter on HiXray (27%), cosmetic on HiXray (60%), scissors on SIXray (66%).
- An item counts as found when its score is 0.25 or more.

<a href="../images/misses.jpg"><img src="../images/misses.jpg" width="700" alt="Three missed threats"></a>

## Is the score real?

The score was so much higher than in version 2 that I did not trust it at first. So [`scripts/check_leaks.py`](../scripts/check_leaks.py) looks for the most similar training bag of every test bag, and scores the test bags in three groups.

| Test bags (a third of each scanner) | Bags | mAP@50 |
|---|---|---|
| Least like the training bags | 3,256 | 89.1% |
| In the middle | 3,255 | 89.8% |
| Most like the training bags | 3,253 | 85.7% |

A few bags were scanned twice under different numbers. 100 test bags could be such a second scan of a training bag. Without them the score is the same: 88.8% with them, 88.7% without.

If copies made the score, it would fall hard in the first group.

## References

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics). I use the network and the box loss. The training loop, the data loader and the label rules are my own.
