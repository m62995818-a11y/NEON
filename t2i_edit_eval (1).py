"""
이미지 생성/편집 평가 미니 툴킷 (학습용)
- VQAScore 방식 정렬 점수  : 'VQA 모델이 "예"라고 답할 확률'
- 다차원 점수 (MPS 방식)   : 미학 / 의미 정렬 / 디테일 / 종합
- 편집 평가 (GIE-Bench 등) : 명령 준수 + 비대상 영역 보존 + 품질, 과잉 수정 탐지
- 메타 평가                : 지표 점수가 인간 점수와 얼마나 맞는지(순위 상관, 쌍 일치율)
- 벤치마크 드리프트 점검   : 모델 그룹별 인간과의 일치율 비교

실제 VQA/MLLM 모델은 함수로 꽂아 쓰도록 비워 두었고, 데모는 가짜 모델을 씁니다.
필요한 것: pip install numpy
"""
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# 이미지는 (H, W, 3) float 배열, 값 범위 0~1 로 가정합니다.
VQAFn = Callable[[np.ndarray, str], float]  # (이미지, 질문) -> "예" 확률 0~1


# ---------------------------------------------------------------- 1. 정렬 점수
def vqa_score(image: np.ndarray, prompt: str, vqa_yes_prob: VQAFn) -> float:
    """VQAScore: 'VQA 모델이 이 이미지가 프롬프트와 맞다고 답할 확률'을 점수로 씁니다."""
    question = f'Does this figure show "{prompt}"? Please answer yes or no.'
    return float(vqa_yes_prob(image, question))


# ---------------------------------------------------------------- 2. 다차원 점수
@dataclass
class MultiDimScore:
    aesthetics: float
    alignment: float
    detail: float
    overall: float


def multi_dim_score(image, prompt, scorers: dict) -> MultiDimScore:
    """단일 숫자 대신 4개 차원으로 평가합니다. scorers에 차원별 함수를 꽂습니다."""
    a = scorers["aesthetics"](image, prompt)
    s = scorers["alignment"](image, prompt)
    d = scorers["detail"](image, prompt)
    overall = 0.25 * a + 0.5 * s + 0.25 * d  # 가중치는 예시일 뿐, 인간 선호로 학습해야 합니다
    return MultiDimScore(a, s, d, overall)


# ---------------------------------------------------------------- 3. 편집 평가
def preservation_score(source: np.ndarray, edited: np.ndarray, edit_mask: np.ndarray) -> float:
    """편집 대상 밖(mask==0)이 얼마나 그대로인지. 1.0이면 완전 보존."""
    outside = edit_mask == 0
    if not outside.any():
        return 1.0
    diff = np.abs(source - edited)[outside].mean()
    return float(1.0 - diff)


def instruction_following(edited: np.ndarray, checks: Sequence[str], vqa_yes_prob: VQAFn) -> float:
    """자동 생성한 예/아니오 질문들의 통과 비율 (기능적 정확성 검증)."""
    if not checks:
        return 0.0
    passed = [vqa_yes_prob(edited, q) >= 0.5 for q in checks]
    return float(np.mean(passed))


@dataclass
class EditResult:
    instruction: float
    preservation: float
    quality: float
    overall: float
    over_edited: bool


def evaluate_edit(source, edited, edit_mask, checks, vqa_yes_prob, quality_fn, over_edit_threshold=0.9):
    inst = instruction_following(edited, checks, vqa_yes_prob)
    pres = preservation_score(source, edited, edit_mask)
    qual = float(quality_fn(edited))
    # 기하평균: 한 축이 0에 가까우면 전체도 낮아져 '명령만 잘 따르는 과잉 수정'을 걸러냅니다.
    overall = float((max(inst, 1e-6) * max(pres, 1e-6) * max(qual, 1e-6)) ** (1 / 3))
    # 명령은 잘 따르지만 비대상 영역을 많이 바꾼 경우
    over_edited = inst >= over_edit_threshold and pres < 0.9
    return EditResult(inst, pres, qual, overall, over_edited)


# ---------------------------------------------------------------- 4. 메타 평가
def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x))
    for v in np.unique(x):  # 동점은 평균 순위
        idx = x == v
        ranks[idx] = ranks[idx].mean()
    return ranks


def spearman(metric: Sequence[float], human: Sequence[float]) -> float:
    """지표 점수와 인간 점수의 순위 상관 (1에 가까울수록 인간과 잘 맞음)."""
    r1, r2 = _ranks(np.asarray(metric, float)), _ranks(np.asarray(human, float))
    return float(np.corrcoef(r1, r2)[0, 1])


def pairwise_agreement(metric: Sequence[float], human: Sequence[float]) -> float:
    """두 이미지 중 어느 쪽이 더 나은가에서 지표와 인간이 같은 쪽을 고른 비율."""
    m, h = np.asarray(metric, float), np.asarray(human, float)
    agree, total = 0, 0
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            if h[i] == h[j]:
                continue
            total += 1
            agree += (m[i] - m[j]) * (h[i] - h[j]) > 0
    return agree / total if total else float("nan")


# ---------------------------------------------------------------- 5. 드리프트 점검
def drift_report(groups: dict) -> dict:
    """groups = {그룹이름: (지표 점수들, 인간 점수들)}
    예: 구형 모델 그룹 vs 최신 모델 그룹. 일치율이 크게 떨어지면 벤치마크 드리프트 의심."""
    return {name: pairwise_agreement(m, h) for name, (m, h) in groups.items()}


# ---------------------------------------------------------------- 데모 (가짜 모델)
def _fake_vqa(image: np.ndarray, question: str) -> float:
    """진짜 VQA 모델 대신: 이미지가 밝을수록 '예' 확률이 높다고 가정."""
    return float(np.clip(image.mean() * 1.5, 0, 1))


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # 1) 정렬 점수
    img = rng.random((64, 64, 3))
    print("VQAScore:", round(vqa_score(img, "a red cube on a blue ball", _fake_vqa), 3))

    # 2) 다차원 점수
    scorers = {
        "aesthetics": lambda im, p: float(im.std() * 2),
        "alignment": lambda im, p: _fake_vqa(im, p),
        "detail": lambda im, p: float(np.abs(np.diff(im, axis=0)).mean() * 2),
    }
    print("다차원:", multi_dim_score(img, "a cat", scorers))

    # 3) 편집 평가: 오른쪽 절반만 편집해야 하는 과제
    src = rng.random((64, 64, 3))
    mask = np.zeros((64, 64), dtype=int)
    mask[:, 32:] = 1
    good = src.copy()
    good[:, 32:] = np.clip(good[:, 32:] + 0.3, 0, 1)  # 대상 영역만 수정
    bad = np.clip(src + 0.3, 0, 1)                    # 전체를 수정(과잉 수정)
    checks = ["Is the right half brighter?", "Is the image still a scene?"]
    for name, edited in [("정상 편집", good), ("과잉 수정", bad)]:
        r = evaluate_edit(src, edited, mask, checks, _fake_vqa, lambda im: 0.8)
        print(name, "->", r)

    # 4) 메타 평가: 가짜 인간 점수와 지표 점수
    human = rng.integers(1, 6, size=40).astype(float)
    metric_good = human + rng.normal(0, 0.7, 40)   # 인간과 잘 맞는 지표
    metric_bad = rng.normal(0, 1, 40)              # 무관한 지표
    print("Spearman 좋은지표/나쁜지표:",
          round(spearman(metric_good, human), 2), round(spearman(metric_bad, human), 2))

    # 5) 드리프트: 최신 모델에서 일치율이 떨어지는 상황을 흉내
    old_h = rng.integers(1, 6, 40).astype(float)
    new_h = rng.integers(1, 6, 40).astype(float)
    report = drift_report({
        "구형 모델 그룹": (old_h + rng.normal(0, 0.5, 40), old_h),
        "최신 모델 그룹": (rng.normal(0, 1, 40), new_h),
    })
    print("그룹별 인간 일치율:", {k: round(v, 2) for k, v in report.items()})
