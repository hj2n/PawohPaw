#!/bin/bash
# 와우와우 2차 30장 학습 → 1차 25장(다른 개)·제니 채점 (10-28). prep_b2.py 설명 참고. run_ww30.sh·run_mix.sh 를 먼저 돌려 둔다.
# docker run --rm --gpus all -e PYTHONUTF8=1 -v "<전달본>:/ssafy:ro" -v "<ai/experiments>:/exp" \
#   -v "<splits/ww_company30>:/wwc" -v "<splits/ww_company30b>:/wwb" cvat-autolabel:creamoff-2.73.1 bash /exp/finetune/run_b2.sh
set -uo pipefail
bash /exp/run/setup.sh > /dev/null 2>&1
cd /work/ssafy/paw_eval
date
mkdir -p /tmp/mix2/images
ln -sf /ssafy/dataset/keypoints_260820/images/* /wwb/images/* /tmp/mix2/images/
python /exp/finetune/prep_b2.py --coco /wwb/all.json --dump /wwb/kp_dump_ww-company30b.jsonl
python /exp/finetune/run_queue_ww.py /exp/finetune/queue_b2.jsonl
date
