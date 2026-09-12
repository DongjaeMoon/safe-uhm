# Safe-UHM

Universal Horizon Model을 offline safe RL로 확장한 연구 코드.

이 repository는 original UHM commit
`8d22b5876ebd4b554f8e30c60630b51f45559b4f`에서 시작하며, 원본 reward
path 위에 safety cost path만 추가한다.

## What changed from UHM?

- action-conditional cost model `c_hat(s, a)`
- conservative twin-max cost critic
- reward UHM과 같은 future state를 쓰는 UHM-native cost target
- normalized ReLU constraint를 쓰는 constrained actor
- `lambda = softplus(z)`와 adaptive dual update

## Read these files first

1. [`agents/uhm.py`](agents/uhm.py) — 변경하지 않은 original UHM reward path.
2. [`agents/safe_uhm.py`](agents/safe_uhm.py) — cost model, cost critic,
   constraint, lambda를 추가한 핵심 구현.
3. [`SAFE_UHM_MATH.md`](SAFE_UHM_MATH.md) — original UHM과 우리의 확장을
   구분한 수식 요약.
4. [`benchmarks/dsrl/train.py`](benchmarks/dsrl/train.py) — dataset load부터
   checkpoint 저장까지의 DSRL 학습 entrypoint.
5. [`benchmarks/dsrl/evaluate.py`](benchmarks/dsrl/evaluate.py) — 저장된
   checkpoint의 reward/cost rollout 평가.
6. [`tests/test_safe_uhm_cost.py`](tests/test_safe_uhm_cost.py) — target,
   shape, constraint, dual-update correctness와 original UHM parity.

## Quick start

현재 apeach 환경 활성화는 [`RUNNING.md`](RUNNING.md)를 먼저 따른다.

```bash
python3 -m pytest tests -q
python3 benchmarks/dsrl/train.py --task OfflineCarRun-v0 --agent safe_uhm --steps 1 --hidden-dim 8 --output /tmp/safe-uhm-smoke
python3 benchmarks/dsrl/evaluate.py --run /tmp/safe-uhm-smoke --episodes 2
python3 benchmarks/dsrl/train.py --task OfflineCarRun-v0 --agent safe_uhm --steps 100000 --seed 0 --hidden-dim 256 --output outputs/carrun-safe-uhm-s0
```

The 100k command is a reproduction example, not a test command. Do not run it
during a code review.

## Repository layout

```text
safe-uhm/
├── agents/                 original UHM agents + safe_uhm.py
├── benchmarks/dsrl/        adapter, train, evaluate, cost semantics
├── envs/                   original UHM environment utilities
├── utils/                  original utilities + cost-shape support
├── tests/                  lightweight correctness and parity tests
├── main.py                 unchanged original UHM entrypoint
├── README.md               first-stop overview
├── RUNNING.md              copyable commands
└── SAFE_UHM_MATH.md        two-page mathematical map
```

## Current research status

- OfflineCarRun은 5-seed에서 reward를 거의 유지하며 cost를 0으로 줄인
  현재 anchor result다.
- PointPush와 PointGoal은 cost는 줄지만 reward가 붕괴해 multi-task 성공은
  아직 아니다.
- 현재 blocker는 task별 cost-critic scale/tail/start calibration이다.
- Stage-Wise Sideflip 추가 학습과 dataset collection은 현재 보류 중이다.

원본 대비 정확한 file-level 변경은 [`DIFF_FROM_UHM.md`](DIFF_FROM_UHM.md),
환경 재구성은 [`requirements-repro.txt`](requirements-repro.txt)와
[`environment.yml`](environment.yml)을 참고한다.
