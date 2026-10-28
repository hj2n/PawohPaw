"""기업 정답(제니)과 와우와우 25장(기업 방식, 10-28)을 섞는 실험 데이터와 대기열 (10-28).

    python /exp/finetune/prep_mix.py --coco /wwc/all.json --dump /wwc/kp_dump_ww-company30.jsonl

물음 1. 제니 라벨로 학습한 모델이 다른 개에서도 좋아지나 → 제니 전체로 학습, 와우와우 25장(gt_ww30)으로 채점
물음 2. 와우와우 25장을 더하면 도움이 되나 → 제니 반쪽 vs 제니 반쪽 + 25장으로 학습, 나머지 반쪽으로 채점
- gt_ww30 의 touched 는 오토라벨(덤프)에서 1px 넘게 옮긴 점. '고친 점만' 값이 내가 고친 점이 된다.
- 학습은 cv/make_queue3.py 의 PARK(머리만), 채점 상자와 같은 상자. 사진은 /tmp/mix/images 한 곳에 모아 둔다(run_mix.sh).
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

D = Path("/exp/cv/data")
PARK = {"train": "head", "lr": 5e-5, "epochs": 100, "batch": 32, "rot": 15, "scale": [0.8, 1.2]}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(d, p):
    Path(p).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def merge(a, b):
    """두 학습 COCO 를 합친다. b 의 id 를 a 뒤로 민다."""
    out = copy.deepcopy(a)
    oi = max(i["id"] for i in a["images"]) + 1
    oa = max(x["id"] for x in a["annotations"]) + 1
    for im in b["images"]:
        out["images"].append({**im, "id": im["id"] + oi})
    for x in b["annotations"]:
        out["annotations"].append({**x, "id": x["id"] + oa, "image_id": x["image_id"] + oi})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--queue", default="/exp/finetune/queue_mix.jsonl")
    a = ap.parse_args()

    # 채점용 정답: 와우와우 25장 + touched
    g = load(a.coco)
    auto = {}
    for line in open(a.dump, encoding="utf-8"):
        j = json.loads(line)
        auto[j["frame_name"]] = np.array(j["keypoints"], float)[:22, :2]
    names = {im["id"]: im["file_name"].split("/")[-1] for im in g["images"]}
    for x in g["annotations"]:
        A, k = auto[names[x["image_id"]]], x["keypoints"]
        t = [
            int(k[3 * i + 2] > 0 and np.hypot(k[3 * i] - A[i, 0], k[3 * i + 1] - A[i, 1]) > 1)
            for i in range(22)
        ]
        x["attributes"] = {**x.get("attributes", {}), "touched": t, "n_touched": sum(t)}
    save(g, D / "gt_ww30.json")
    print(
        "gt_ww30",
        len(g["images"]),
        "images",
        sum(x["attributes"]["n_touched"] for x in g["annotations"]),
        "touched",
    )

    ww = load(D / "tr_ww30_label.json")
    for f in (0, 1):
        m = merge(load(D / f"tr_f{f}_gt_occ0_boxeval_untkeep.json"), ww)
        save(m, D / f"tr_mix_f{f}.json")
        print(f"tr_mix_f{f}", len(m["images"]), "images")

    img = {"img-dir": "/tmp/mix/images"}
    jobs = [
        {
            "id": "M_base_fs-v4",
            "group": "섞기",
            "fold": "all",
            "desc": "fs-v4 → 와우와우 25장 채점",
            "tests": ["ww30"],
        }
    ]
    for s in (0, 1, 2):
        jobs.append(
            {
                "id": f"M_jenny_all_s{s}",
                "group": "섞기",
                "fold": "all",
                "desc": "제니 전체로 머리만 학습 → 와우와우 25장 채점",
                "tests": ["ww30"],
                "train": {
                    **PARK,
                    **img,
                    "data": "tr_fall_gt_occ0_boxeval_untkeep.json",
                    "padding": 1.25,
                    "seed": s,
                },
            }
        )
        for f in (0, 1):
            for tag, data in (
                ("jenny", f"tr_f{f}_gt_occ0_boxeval_untkeep.json"),
                ("mix", f"tr_mix_f{f}.json"),
            ):
                jobs.append(
                    {
                        "id": f"M_{tag}_f{f}_s{s}",
                        "group": "섞기",
                        "fold": f,
                        "desc": f"제니 반쪽 {f}{' + 와우와우 25장' if tag == 'mix' else ''}로 머리만 학습 → 반쪽 {1 - f}·와우와우 채점",
                        "tests": [f"f{1 - f}"] + (["ww30"] if tag == "jenny" else []),
                        "train": {**PARK, **img, "data": data, "padding": 1.25, "seed": s},
                    }
                )
    Path(a.queue).write_text(
        "\n".join(json.dumps(j, ensure_ascii=False) for j in jobs) + "\n", encoding="utf-8"
    )
    print(len(jobs), "jobs →", a.queue)


if __name__ == "__main__":
    main()
