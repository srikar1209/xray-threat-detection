# Triage report

From boxes to one answer per bag: clear, review or alarm.

## Honest scores

A detector says "0.6", but that does not mean right in 60% of the cases. Calibration fixes this. The gap between what the score says and what happens is {{ece_raw}} before and **{{ece}}** after (0 is perfect).

## Three answers

{{triage_table}}

- **Clear:** no threat has a score above {{low}}.
- **Alarm:** a threat has a score above {{high}}.
- **Review:** everything between. A person should look.

The limits are set on validation bags, never on test bags.

{{triage_note}}

{{triage_scanner_table}}

## Two pictures of the same bag

DvXray scans every bag from two sides. A gun that is hidden in one picture is often easy to see in the other one.

{{views_table}}

{{views_bags}} test bags. The limit is set so that 90% of the bags with a threat are stopped.

## Unknown scanners

The app checks simple picture statistics (colors, brightness, contrast, sharpness). To test it, I hide one scanner at a time.

{{drift_table}}

It notices scanners that look different and misses similar ones. False warnings: {{drift_false}}.

## The live system

I sent {{live_bags}} test bags as original pictures through the system behind the app, and compared it with the study code. Same decision for {{live_same}} of the bags. mAP@50 is {{live_map}}, against {{live_study}} in the study.

## References

- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
