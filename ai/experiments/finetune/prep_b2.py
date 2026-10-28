"""와우와우 2차 30장(기업 방식, CVAT 태스크 19)으로 학습해 1차 25장(다른 개 채점용)에서 채점 (10-28).

    python /exp/finetune/prep_b2.py --coco /wwb/all.json --dump /wwb/kp_dump_ww-company30b.jsonl

- 1차 25장(gt_ww30.json, prep_mix.py 가 만듦)은 학습에 넣지 않는다. 같은 촬영 묶음도 없다(select30.py --exclude).
- 세 가지 × 시드 3: 2차 라벨 / 같은 사진에 오토라벨 좌표(대조군) / 제니 전체 + 2차 라벨. 머리만 학습, 채점 상자.
- 채점: 1차 25장(ww30) 과 제니 전체(fall).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/exp/cv")
sys.path.insert(0, "/exp/finetune")
from prep_cv import dump, to_train  # noqa: E402
from prep_mix import PARK, load, merge, save  # noqa: E402

D = Path("/exp/cv/data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--queue", default="/exp/finetune/queue_b2.jsonl")
    a = ap.parse_args()
    d = load(a.coco)
    auto = {}
    for line in open(a.dump, encoding="utf-8"):
        j = json.loads(line)
        auto[j["frame_name"]] = np.array(j["keypoints"], float)[:22, :2]
    names = {im["id"]: im["file_name"].split("/")[-1] for im in d["images"]}
    c = json.loads(json.dumps(d))
    for an in c["annotations"]:
        A, k = auto[names[an["image_id"]]], an["keypoints"]
        for i in range(22):
            if k[3 * i + 2]:
                k[3 * i], k[3 * i + 1] = float(A[i, 0]), float(A[i, 1])
    for tag, src in (("label", d), ("auto", c)):
        t, kept = to_train(src, {}, "gt", 0, "eval", "keep")
        dump(t, D / f"tr_b2_{tag}.json")
        print(tag, len(t["images"]), "images", kept, "points")
    m = merge(load(D / "tr_fall_gt_occ0_boxeval_untkeep.json"), load(D / "tr_b2_label.json"))
    save(m, D / "tr_b2_jenny.json")
    print("jenny+b2", len(m["images"]), "images")

    img = {"img-dir": "/tmp/mix2/images"}
    jobs = []
    for tag, what in (
        ("label", "2차 라벨 30장"),
        ("auto", "2차 30장 오토라벨 좌표(대조군)"),
        ("jenny", "제니 전체 + 2차 라벨 30장"),
    ):
        for s in (0, 1, 2):
            jobs.append(
                {
                    "id": f"B2_{tag}_s{s}",
                    "group": "와우와우2차",
                    "fold": "all",
                    "desc": f"{what}로 머리만 학습 → 1차 25장·제니 채점",
                    "tests": ["ww30", "fall"],
                    "train": {
                        **PARK,
                        **img,
                        "data": f"tr_b2_{tag}.json",
                        "padding": 1.25,
                        "seed": s,
                    },
                }
            )
    Path(a.queue).write_text(
        "\n".join(json.dumps(j, ensure_ascii=False) for j in jobs) + "\n", encoding="utf-8"
    )
    print(len(jobs), "jobs →", a.queue)


if __name__ == "__main__":
    main()
