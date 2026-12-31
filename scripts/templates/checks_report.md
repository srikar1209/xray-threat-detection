# Checks report

Outlines, heat maps, picture damage, size and speed.

## Outlines

A small U-Net ({{seg_m}} million weights) draws the exact shape inside each box. IoU is the overlap with the real shape: 100% is perfect.

{{seg_table}}

Trained on {{seg_n}} outlines from PIDray and PIXray. On the other scanners I can show outlines, but not measure them.

## Did it look at the right place?

<a href="../images/gradcam.jpg"><img src="../images/gradcam.jpg" width="700" alt="GradCAM heat maps"></a>

GradCAM draws a heat map of what the model used. A nice picture proves nothing, so I tested it in two ways ({{explain_bags}} bags):

{{explain_table}}

## Picture damage

<a href="../images/robustness.png"><img src="../images/robustness.png" width="600" alt="Score after picture damage"></a>

Seven kinds of damage, three strengths each. The model keeps {{robust}} of its score on average. mAP@50 without damage is {{robust_clean}} on these {{robust_bags}} bags.

{{robust_table}}

## Size and speed

{{int8_table}}

INT8 stores every weight in one byte. The small model barely loses anything, so the browser uses it. The big model loses {{int8_loss}} points, so it stays in full precision.

The full system (three looks, calibration, outlines) needs {{speed}} per bag on {{cores}} CPU cores.

## References

- Selvaraju et al. (2017), [Grad-CAM](https://arxiv.org/abs/1610.02391)
- Ronneberger et al. (2015), [U-Net](https://arxiv.org/abs/1505.04597)
