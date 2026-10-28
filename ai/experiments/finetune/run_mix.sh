#!/bin/bash
# 기업 정답(제니)과 와우와우 25장을 섞는 실험 (10-28). prep_mix.py 설명 참고. run_ww30.sh 를 먼저 한 번 돌려 둔다.
# docker run --rm --gpus all -e PYTHONUTF8=1 -v "<전달본>:/ssafy:ro" -v "<ai/experiments>:/exp" -v "<splits/ww_company30>:/wwc" \
#   cvat-autolabel:creamoff-2.73.1 bash /exp/finetune/run_mix.sh
set -uo pipefail
bash /exp/run/setup.sh > /dev/null 2>&1
cd /work/ssafy/paw_eval
date
mkdir -p /tmp/mix/images
ln -sf /ssafy/dataset/keypoints_260820/images/* /wwc/images/* /tmp/mix/images/
python /exp/finetune/prep_mix.py --coco /wwc/all.json --dump /wwc/kp_dump_ww-company30.jsonl
python /exp/finetune/run_queue_ww.py /exp/finetune/queue_mix.jsonl
date
