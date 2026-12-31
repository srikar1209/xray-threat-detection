# Detection report

What is in the bag, and where? Tested on {{n_test}} bags from seven datasets.

<a href="../images/before_after.png"><img src="../images/before_after.png" width="600" alt="Version 1, 2 and 3 on six scanners"></a>

## Score per scanner

{{full_table}}

- mAP@50 is scored per scanner, on the classes that its dataset labels, then averaged over the six older scanners. PIXray is new in version 3, so it stands alone.
- No bag number and no scan block is in both training and test. The test bags of the six older scanners are the same in every version. A checksum proves it.
- "Three looks" means: the model sees the bag as it is, flipped left to right, and flipped upside down. The boxes are joined.

## What did each part bring?

mAP@50 on all classes, one look, six scanners.

{{fix_effect}}

## The two models

{{models_table}}

{{biggest_note}}

## Where it fails

{{error_table}}

{{error_notes}}

<a href="../images/misses.jpg"><img src="../images/misses.jpg" width="700" alt="Three missed threats"></a>

## Is the score real?

The score was so much higher than in version 2 that I did not trust it at first. So [`scripts/check_leaks.py`](../scripts/check_leaks.py) looks for the most similar training bag of every test bag, and scores the test bags in three groups.

{{leak_table}}

{{leak_note}}

If copies made the score, it would fall hard in the first group.

## References

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics). I use the network and the box loss. The training loop, the data loader and the label rules are my own.
