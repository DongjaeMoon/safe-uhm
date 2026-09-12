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

현재 메인 서버는 `togepi`이며 Python 3.10.20의 `safe-uhm-dsrl` 환경을
사용한다. 아래는 GPU 0에서 검증한 unit test와 CarRun smoke다.
의존성 / import / GPU 확인은 [`RUNNING.md`](RUNNING.md)를 따른다.

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate safe-uhm-dsrl
cd ~/safe-uhm
export CUDA_VISIBLE_DEVICES=0
export DSRL_DATASET_DIR="$HOME/datasets/dsrl"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_MODE=offline

python3 -m pytest tests -q
rm -rf /tmp/safe-uhm-smoke
python3 benchmarks/dsrl/train.py --task OfflineCarRun-v0 --agent safe_uhm --steps 1 --hidden-dim 8 --output /tmp/safe-uhm-smoke
test -f /tmp/safe-uhm-smoke/run.json
python3 benchmarks/dsrl/evaluate.py --run /tmp/safe-uhm-smoke --episodes 2
```

`/tmp/safe-uhm-smoke`는 삭제 후 다시 생성하는 임시 출력이다.
이 smoke는 실행환경 확인용이며 연구 benchmark 결과가 아니다.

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
DSRL 환경 명세는 [`requirements-dsrl.txt`](requirements-dsrl.txt)와
[`environment.yml`](environment.yml)을 참고한다. 기존 `~/repos/DSRL`은
commit `71064f21976f59c8f7139d00f1294963a1558369`의 editable install이다.
`requirements.txt`도 DSRL을 기본으로 설치하고, `requirements-repro.txt`는
deprecated된 DSRL compatibility alias다.

Original UHM / OGBench는 [`requirements-ogbench.txt`](requirements-ogbench.txt)를
사용하는 별도 환경으로 분리한다. MuJoCo 버전 충돌 때문에 DSRL 환경과 합치지
않는다. OGBench 환경은 이번 togepi 복구에서 설치하거나 검증하지 않았다.
