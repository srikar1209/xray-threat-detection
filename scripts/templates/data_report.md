# Data report

Seven public datasets, one list of 20 items, and splits without leaks.

## Bags

{{data_table}}

{{n_clean}} of the training bags are known to be clean (no threat inside).

## Each dataset labels different items

{{labels_table}}

An empty cell does not mean that the item is not there. It means that nobody labeled it. How the training deals with this is in the [ghosts report](ghosts_report.md).

## Three leaks

With leaks, scores look better and mean less. A leak here means: almost the same bag is in training and in test.

1. **DvXray** takes two pictures of each bag. The public split puts them on different sides for {{leak_dv}} of {{leak_dv_all}} bags. I split by bag.
2. **SIXray** (the common YOLO copy) scans the same bag many times in a row, then splits at random. I split by blocks of 25 scans.
3. **PIDray** has the same problem with a random split: 98% of test bags would have a neighbor in training. I keep neighbors together.

CLCXray also scans the same packed bags again, minutes apart. I split it by time.

After that, one more step: a training bag that looks almost the same as a validation or test bag is dropped.

{{dropped_table}}

## Rebuild it

```bash
python -m xray_threat.prepare        # downloads and prepares all seven datasets
```

Download links and licenses are in [`data/README.md`](../data/README.md).
