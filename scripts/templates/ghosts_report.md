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

{{partial_note}}

<a href="../images/unlabelled.jpg"><img src="../images/unlabelled.jpg" width="700" alt="Phones and laptops found on scanners that never labeled them"></a>

## Ghosts

{{ghost_note}}

{{ghost_table_full}}

{{ghost_end}}

## Clean bags

{{clean_rule}}

{{clean_table}}

## Run it again

```bash
python scripts/check_ghosts.py v3=runs/v3/s640_fix      # ghosts and hidden threats
python scripts/check_unlabelled.py runs/v3/s640_fix     # everyday items nobody labeled
python scripts/check_clean_rule.py                      # the clean-bag rule alone
```
