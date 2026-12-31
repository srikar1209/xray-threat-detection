# Checks report

Outlines, heat maps, picture damage, size and speed.

## Outlines

A small U-Net (0.87 million weights) draws the exact shape inside each box. IoU is the overlap with the real shape: 100% is perfect.

| Method | Mean IoU |
|---|---|
| The whole box | 38% |
| Dark pixels in the box (Otsu) | 46% |
| **U-Net** | **88%** |

Trained on 19,545 outlines from PIDray and PIXray. On the other scanners I can show outlines, but not measure them.

## Did it look at the right place?

<a href="../images/gradcam.jpg"><img src="../images/gradcam.jpg" width="700" alt="GradCAM heat maps"></a>

GradCAM draws a heat map of what the model used. A nice picture proves nothing, so I tested it in two ways (360 bags):

| Test | GradCAM | Random |
|---|---|---|
| The hottest point is on the item | **94%** | 10% |
| The score drops by this much when I cover the hottest 10% of the bag | **54 points** | 11 points |

## Picture damage

<a href="../images/robustness.png"><img src="../images/robustness.png" width="600" alt="Score after picture damage"></a>

Seven kinds of damage, three strengths each. The model keeps 89% of its score on average. mAP@50 without damage is 92% on these 420 bags.

| Damage | Weak | Medium | Strong |
|---|---|---|---|
| Noise | 89% | 66% | 54% |
| Blur | 92% | 82% | 52% |
| JPEG | 91% | 90% | 82% |
| Darker | 91% | 91% | 87% |
| Lighter | 92% | 90% | 85% |
| Dead lines | 92% | 92% | 86% |
| Other colors | 90% | 80% | 61% |

## Size and speed

| Model | Format | Size | One look | mAP@50 (1,050 bags) |
|---|---|---|---|---|
| YOLO11s, 640 px | full | 37.9 MB | 170 ms | 89.4% |
| YOLO11s, 640 px | INT8 | 10.1 MB | 156 ms | 86.8% |
| YOLO11n, 512 px | full | 10.5 MB | 40 ms | 84.2% |
| YOLO11n, 512 px | INT8 | 3.1 MB | 34 ms | 84.3% |

INT8 stores every weight in one byte. The small model barely loses anything, so the browser uses it. The big model loses 3 points, so it stays in full precision.

The full system (three looks, calibration, outlines) needs 0.6 s per bag on 2 CPU cores.

## References

- Selvaraju et al. (2017), [Grad-CAM](https://arxiv.org/abs/1610.02391)
- Ronneberger et al. (2015), [U-Net](https://arxiv.org/abs/1505.04597)
