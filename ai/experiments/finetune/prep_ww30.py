"""와우와우 30장 기업 방식 라벨(CVAT 태스크 18, 10-28) → cv 틀 학습 데이터와 대기열.

    python /exp/finetune/prep_ww30.py --coco /wwc/all.json --dump /wwc/kp_dump_ww-company30.jsonl

- 라벨: cvat_to_coco.py 결과(all.json, unusable·미검토 grade 제외 25장).
- 대조군: 같은 장·같은 가시성에 좌표만 오토라벨(덤프) 값 → 라벨이 바뀐 효과와 학습 자체 효과를 가른다.
- 상자는 채점과 같게(to_train box="eval"), 학습 설정은 cv/make_queue3.py 의 PARK(머리만)·전체 학습.
- 채점: 기업 정답 전체(fall, 제니 221건), flip 있음·없음. 결과는 cv/results.jsonl.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/exp/cv")
from prep_cv import dump, to_train  # noqa: E402

D = Path("/exp/cv/data")
PARK = {"train": "head", "lr": 5e-5, "epochs": 100, "batch": 32, "rot": 15, "scale": [0.8, 1.2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--img-dir", default="/wwc")
    ap.add_argument("--queue", default="/exp/finetune/queue_ww30.jsonl")
    a = ap.parse_args()
    d = json.load(open(a.coco, encoding="utf-8"))
    auto = {}
    for line in open(a.dump, encoding="utf-8"):
        j = json.loads(line)
        auto[j["frame_name"]] = np.array(j["keypoints"], float)[:22, :2]
    names = {im["id"]: im["file_name"].split("/")[-1] for im in d["images"]}
    c = json.loads(json.dumps(d))
    for an in c["annotations"]:
        A = auto[names[an["image_id"]]]
        k = an["keypoints"]
        for i in range(22):
            if k[3 * i + 2]:
                k[3 * i], k[3 * i + 1] = float(A[i, 0]), float(A[i, 1])
    D.mkdir(parents=True, exist_ok=True)
    for tag, src in (("label", d), ("auto", c)):
        t, kept = to_train(src, {}, "gt", 0, "eval", "keep")
        dump(t, D / f"tr_ww30_{tag}.json")
        print(tag, len(t["images"]), "images", kept, "points")

    img = {"img-dir": f"{a.img_dir}/images"}
    jobs = []
    for tag, what in (
        ("label", "기업 방식 라벨 25장"),
        ("auto", "같은 25장 오토라벨 좌표(대조군)"),
    ):
        for mode, cfg in (("head", {**PARK}), ("full", {})):
            for s in (0, 1, 2):
                jobs.append(
                    {
                        "id": f"W30_{tag}_{mode}_s{s}",
                        "group": "와우와우30",
                        "fold": "all",
                        "desc": f"{what}로 {'머리만' if mode == 'head' else '전체'} 학습, 채점 상자 → 제니 전체 채점",
                        "tests": ["fall"],
                        "keep_weights": 0,
                        "train": {
                            **cfg,
                            **img,
                            "data": f"tr_ww30_{tag}.json",
                            "padding": 1.25,
                            "seed": s,
                        },
                    }
                )
    jobs.insert(
        0,
        {
            "id": "W30_base_fs-v4",
            "group": "와우와우30",
            "fold": "all",
            "desc": "fs-v4 그대로 → 제니 전체 채점",
            "tests": ["fall"],
        },
    )
    Path(a.queue).write_text(
        "\n".join(json.dumps(j, ensure_ascii=False) for j in jobs) + "\n", encoding="utf-8"
    )
    print(len(jobs), "jobs →", a.queue)


if __name__ == "__main__":
    main()
