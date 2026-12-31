#!/usr/bin/env bash
# Everything, from the raw data to the README. Each step can be started again.
# Part 2 trains on a GPU (about 10 hours on two free Kaggle T4 cards). The rest runs on a CPU.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Study with 50 guns: which extra data helps?
python -m xray_threat.data
python -m xray_threat.synth
python -m xray_threat.item_diffusion train && python -m xray_threat.item_diffusion make
for s in 0 1 2; do for a in real oversample naive physics diffusion; do python -m xray_threat.train_yolo --arm $a --seed $s; done; done
python -m xray_threat.external
python -m xray_threat.evaluate
BEST=runs/yolo_physics_s1
python -m xray_threat.calibrate --run $BEST
python -m xray_threat.second_look --run $BEST
python -m xray_threat.openvocab --yolo $BEST/weights/last.pt

# 2. Version 3: data, then two detectors at the same time. Import notebooks/kaggle_train.ipynb into Kaggle, or run on your own GPU:
python -m xray_threat.prepare
python scripts/full_bags.py
cp data/v3/info.json results/data_v3.json
[ -f runs/v3/s640/last.pt ] || python -m xray_threat.train --name s640 --model yolo11s --weights yolo11s.pt --imgsz 640 --batch 32 --lr 0.001 --steps 200000 --budget 480 --runs runs/v3 --rare 0
[ -f runs/v3/n512/last.pt ] || python -m xray_threat.train --name n512 --model yolo11n --weights yolo11n.pt --imgsz 512 --batch 64 --lr 0.0015 --steps 200000 --budget 200 --runs runs/v3 --rare 0
# These two long trainings had no penalty for never-labelled threats (--rare 0), so the models drew ghosts. This is the fix, on a CPU.
# A new training has the penalty from the start (it is the default) and should not need this. I did not test that.
BIG=${BIG:-runs/v3/s640_fix} SMALL=${SMALL:-runs/v3/n512_fix}
[ -f $BIG/last.pt ] || python -m xray_threat.train --name s640_fix --model yolo11s --weights runs/v3/s640/last.pt --imgsz 640 --batch 16 --lr 0.0005 --steps 1800 --head-only --runs runs/v3
[ -f $SMALL/last.pt ] || python -m xray_threat.train --name n512_fix --model yolo11n --weights runs/v3/n512/last.pt --imgsz 512 --batch 16 --lr 0.0005 --steps 1800 --head-only --runs runs/v3
python -m xray_threat.segment --save models/segmenter.pt --out results/segmentation.json

for r in big:s640:$BIG small:n512:$SMALL; do IFS=: read n first last <<< "$r"
  python -c "import json,sys; a,b=(json.load(open(f'{d}/info.json')) for d in sys.argv[1:3]); json.dump({**a,'fix':b},open(sys.argv[3],'w'),indent=1)" runs/v3/$first $last results/train_$n.json
done
for f in info:train score:detection score_flips:detection; do s=${f%%:*}; cp runs/v3/m640/$s.json results/${f#*:}_biggest$([ $s = score_flips ] && echo _flips).json; done    # the biggest model, for the table

# 3. Scores
for r in big:$BIG small:$SMALL; do n=${r%%:*} d=${r#*:}
  python -m xray_threat.evaluate_multi --run $d --flips --out results/detection_${n}_flips.json      # three looks. Saves the first look too
  python -m xray_threat.evaluate_multi --run $d --out results/detection_$n.json
done

# 4. Version 2, for the comparison and the partial-label study
python -m xray_threat.multi_data
OLD=data/multi_index.json
python -m xray_threat.train --index $OLD --name main --imgsz 416 --steps 15000 --runs runs/multi --rare 0 --no-clean-rule
for k in on off; do
  python -m xray_threat.train --index $OLD --name partial_$k $([ $k = off ] && echo --no-partial) --steps 3000 --imgsz 320 --runs runs/multi --rare 0 --no-clean-rule
  python -m xray_threat.evaluate_multi --index $OLD --run runs/multi/partial_$k --out results/partial_$k.json
done
python -m xray_threat.evaluate_multi --index $OLD --run runs/multi/main
python -m xray_threat.before_after --v1 $BEST/weights/last.pt --old v2=runs/multi/main --new v3=$BIG v3_small=$SMALL

# 5. Make it small, set the limits, test everything
python -m xray_threat.drift
python -m xray_threat.compress --run $BIG --name detector_v3
python -m xray_threat.compress --run $SMALL --name detector_v3_small --out results/compress_small.json
python -m xray_threat.calibrate_multi --run $BIG --detector detector_v3.onnx
python -m xray_threat.calibrate_multi --run $SMALL --detector detector_v3_small.onnx --save models/inspector_small.json --out results/triage_small.json
python -m xray_threat.bags --run $BIG
python -m xray_threat.errors --run $BIG
python -m xray_threat.robustness --run $BIG --n 60
python -m xray_threat.explain --run $BIG
python scripts/unlabelled.py $BIG
python scripts/ghosts.py v2=runs/multi/main before=runs/v3/s640 v3=$BIG small_before=runs/v3/n512 small=$SMALL
python scripts/count_leaks.py
python scripts/leak_check.py $BIG
python scripts/clean_rule.py          # after training clean_on and clean_off, see the file
python scripts/sd_report.py           # after notebooks/kaggle_stable_diffusion.ipynb

# 6. Pictures, browser demo, README, tests
python scripts/pictures.py $BIG
python scripts/figures_multi.py
python scripts/check_live_system.py $BIG
python scripts/latency.py
python scripts/build_web.py
python scripts/update_readme.py
python -m pytest
