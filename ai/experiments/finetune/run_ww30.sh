#!/bin/bash
# 와우와우 30장 기업 방식 라벨 학습·채점 (10-28). prep_ww30.py 설명 참고.
# docker run --rm --gpus all -e PYTHONUTF8=1 -v "<전달본>:/ssafy:ro" -v "<ai/experiments>:/exp" -v "<splits/ww_company30>:/wwc" \
#   cvat-autolabel:creamoff-2.73.1 bash /exp/finetune/run_ww30.sh
set -uo pipefail
bash /exp/run/setup.sh > /dev/null 2>&1
cd /work/ssafy/paw_eval
D=/exp/cv/data
G=/ssafy/dataset/keypoints_260820
mkdir -p $D
date
[ -f /exp/train/creamoff46.py ] || python /exp/train/make_meta.py --out /exp/train/creamoff46.py
[ -f $D/fs-v4.preds.json ] || python predict.py --model models/fs-v4.toml --device cuda:0 --gt $G/annotations.json --images $G --out $D/fs-v4.preds.json
[ -f $D/gt_fall.json ] || python /exp/cv/prep_cv.py --gt $G/annotations.json --preds $D/fs-v4.preds.json --out $D > /dev/null
python /exp/finetune/prep_ww30.py --coco /wwc/all.json --dump /wwc/kp_dump_ww-company30.jsonl
python /exp/cv/run_queue.py /exp/finetune/queue_ww30.jsonl
date
