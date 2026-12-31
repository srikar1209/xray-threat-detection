# Data report

Seven public datasets, one list of 20 items, and splits without leaks.

## Bags

| Dataset | Training | Validation | Test |
|---|---|---|---|
| PIDray | 7,792 | 463 | 1,200 |
| SIXray | 5,934 | 242 | 467 |
| OPIXray | 6,142 | 600 | 1,776 |
| CLCXray | 7,514 | 842 | 1,203 |
| DvXray | 24,282 | 1,600 | 2,400 |
| HiXray | 35,539 | 600 | 2,000 |
| PIXray | 3,865 | 433 | 718 |
| **Total** | **91,068** | **4,780** | **9,764** |

16,952 of the training bags are known to be clean (no threat inside).

## Each dataset labels different items

| Item | PIDray | SIXray | OPIXray | CLCXray | DvXray | HiXray | PIXray | Training boxes |
|---|---|---|---|---|---|---|---|---|
| Gun | yes | yes |  |  | yes |  | yes | 4,843 |
| Bullet | yes |  |  |  |  |  |  | 227 |
| Knife | yes | yes | yes | yes | yes |  | yes | 16,046 |
| Scissors | yes | yes | yes | yes | yes |  | yes | 6,161 |
| Wrench | yes | yes |  |  | yes |  | yes | 3,907 |
| Pliers | yes | yes |  |  | yes |  | yes | 5,721 |
| Hammer | yes |  |  |  | yes |  | yes | 2,570 |
| Screwdriver |  |  |  |  | yes |  | yes | 1,287 |
| Baton | yes |  |  |  | yes |  | yes | 1,579 |
| Handcuffs | yes |  |  |  |  |  |  | 343 |
| Dart |  |  |  |  | yes |  | yes | 1,297 |
| Firework |  |  |  |  | yes |  | yes | 1,273 |
| Sprayer | yes |  |  | yes | yes |  | yes | 2,499 |
| Lighter | yes |  |  |  | yes | yes | yes | 3,097 |
| Powerbank | yes |  |  |  | yes | yes | yes | 18,599 |
| Liquid |  |  |  | yes |  | yes |  | 11,942 |
| Laptop |  |  |  |  |  | yes |  | 7,790 |
| Phone |  |  |  |  |  | yes |  | 42,449 |
| Tablet |  |  |  |  |  | yes |  | 3,866 |
| Cosmetic |  |  |  |  |  | yes |  | 7,840 |

An empty cell does not mean that the item is not there. It means that nobody labeled it. How the training deals with this is in the [ghosts report](ghosts_report.md).

## Three leaks

With leaks, scores look better and mean less. A leak here means: almost the same bag is in training and in test.

1. **DvXray** takes two pictures of each bag. The public split puts them on different sides for 3,133 of 10,000 bags. I split by bag.
2. **SIXray** (the common YOLO copy) scans the same bag many times in a row, then splits at random. I split by blocks of 25 scans.
3. **PIDray** has the same problem with a random split: 98% of test bags would have a neighbor in training. I keep neighbors together.

CLCXray also scans the same packed bags again, minutes apart. I split it by time.

After that, one more step: a training bag that looks almost the same as a validation or test bag is dropped.

| Dropped from training | Bags |
|---|---|
| turned or changed copies that came with the public SIXray files | 4,152 |
| copy of a validation or test bag, SIXray | 22 |
| copy of a validation or test bag, OPIXray | 367 |
| copy of a validation or test bag, CLCXray | 5 |
| copy of a validation or test bag, DvXray | 1,158 |
| copy of a validation or test bag, HiXray | 156 |
| copy of a validation or test bag, PIXray | 30 |

## Rebuild it

```bash
python -m xray_threat.prepare        # downloads and prepares all seven datasets
```

Download links and licenses are in [`data/README.md`](../data/README.md).
