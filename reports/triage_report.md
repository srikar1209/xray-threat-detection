# Triage report

From boxes to one answer per bag: clear, review or alarm.

## Honest scores

A detector says "0.6", but that does not mean right in 60% of the cases. Calibration fixes this. The gap between what the score says and what happens is 0.081 before and **0.017** after (0 is perfect).

## Three answers

|  | Clear | Review by a person | Alarm |
|---|---|---|---|
| 5,629 bags with a threat | 0.9% | 9.5% | **89.6%** |
| 1,353 clean bags | **80.2%** | 17.7% | 2.1% |

- **Clear:** no threat has a score above 1.1%.
- **Alarm:** a threat has a score above 67%.
- **Review:** everything between. A person should look.

The limits are set on validation bags, never on test bags.

In 97% of the bags with a threat, a box sits on the real item. HiXray stands apart: its only threat is a plastic lighter. There are only 37 such test bags, and 35% of them are cleared.

| Bags with a threat from | Bags | Clear | Review | Alarm |
|---|---|---|---|---|
| PIDray | 1,100 | 1.3% | 3.5% | 95.3% |
| SIXray | 467 | 0.0% | 10.1% | 89.9% |
| OPIXray | 1,776 | 0.3% | 14.8% | 85.0% |
| CLCXray | 553 | 0.4% | 7.4% | 92.2% |
| DvXray | 984 | 1.4% | 12.5% | 86.1% |
| HiXray | 37 | 35.1% | 59.5% | 5.4% |
| PIXray | 712 | 0.0% | 0.6% | 99.4% |

## Two pictures of the same bag

DvXray scans every bag from two sides. A gun that is hidden in one picture is often easy to see in the other one.

|  | Clean bags stopped for nothing |
|---|---|
| First picture only | 1.3% |
| Second picture only | 12.0% |
| The higher score of the two | 1.6% |
| **Both joined by a small model** | **0.9%** |

1,200 test bags. The limit is set so that 90% of the bags with a threat are stopped.

## Unknown scanners

The app checks simple picture statistics (colors, brightness, contrast, sharpness). To test it, I hide one scanner at a time.

| Hidden scanner | Noticed as unknown |
|---|---|
| PIDray | 38% |
| SIXray | 100% |
| OPIXray | 4% |
| CLCXray | 100% |
| DvXray | 34% |
| HiXray | 2% |
| PIXray | 3% |

It notices scanners that look different and misses similar ones. False warnings: 1.4%.

## The live system

I sent 900 test bags as original pictures through the system behind the app, and compared it with the study code. Same decision for 96% of the bags. mAP@50 is 91.8%, against 91.8% in the study.

## References

- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
