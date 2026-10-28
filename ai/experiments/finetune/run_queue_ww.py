"""cv/run_queue.py 에 와우와우 25장 채점(ww30)을 더해 실행한다. 사진은 /wwc, 정답은 cv/data/gt_ww30.json.

cv/run_queue.py 를 고치지 않으려고 TESTS 의 get 만 바꾼다. 'ww30' 은 TESTS 안에 없는 것으로 보여서
offset_analysis(와우와우 원래 라벨 전용)는 돌지 않는다.
"""

import sys

sys.path.insert(0, "/exp/cv")
import run_queue as rq  # noqa: E402


class Tests(dict):
    def get(self, k, default=None):
        if k == "ww30":
            return rq.DATA / "gt_ww30.json", "/wwc"
        return super().get(k, default)


rq.TESTS = Tests(rq.TESTS)

if __name__ == "__main__":
    rq.main()
