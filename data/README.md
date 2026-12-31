# Data

The raw data is not in this repo (about 30 GB, and it belongs to its authors). The app, the API and the browser page work without it. You only need it to train again or to rebuild the results. From the repo root:

```bash
python -m xray_threat.prepare          # downloads all seven datasets, writes data/v3
python scripts/save_full_bags.py       # original test pictures for the live check, writes data/full
```

| Dataset | Download | Used for |
|---|---|---|
| PIDray | [Voxel51/PIDray](https://huggingface.co/datasets/Voxel51/PIDray) | detector, outlines, the study with 50 guns |
| SIXray | [MIRO X-ray collection](https://huggingface.co/datasets/FrenchCastle/xray-baggages-customs) (a YOLO copy with new labels, not the official release) | detector |
| OPIXray | same collection | detector |
| CLCXray | same collection | detector |
| DvXray | same collection | detector, two pictures of one bag |
| HiXray | same collection | detector |
| PIXray | [likaiming/pixray](https://huggingface.co/datasets/likaiming/pixray) | detector, outlines |

Bags per dataset, labels and the leaks that I fixed are in the [data report](../reports/data_report.md).

## Folders

| Folder | What is in it | Made by |
|---|---|---|
| `v3/` | the final data: 91,068 training, 4,780 validation and 9,764 test bags | `xray_threat.prepare` |
| `full/` | original test pictures | `scripts/save_full_bags.py` |
| `multi/` | the data of version 2 | `xray_threat.datasets` |
| `raw/`, `work/`, `external/` | the study with 50 guns | `xray_threat.rare_items` |

## License

All seven datasets are for **academic, non-commercial use only**. Read the terms of each one before you download it. This repo holds only a few example pictures.
