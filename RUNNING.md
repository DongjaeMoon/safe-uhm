# Running Safe-UHM on togepi

2026-09-13에 Python 3.10.20 환경
`/home/intern_dongjae/miniconda3/envs/safe-uhm-dsrl`에서 아래 검증을 수행했다.
실행 범위는 unit test와 CarRun 1-step 학습 / 2-episode 평가다.

## A. 새 SSH session에서 환경 활성화

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate safe-uhm-dsrl
cd ~/safe-uhm

export CUDA_VISIBLE_DEVICES=0
export DSRL_DATASET_DIR="$HOME/datasets/dsrl"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_MODE=offline
```

이후 `python3`는 위 환경의 Python을 사용한다. DSRL은 `~/repos/DSRL`에서
editable install되어 있으므로 별도 `PYTHONPATH`가 필요 없다.
기존 `.bashrc`는 수정하지 않았으며 conda 환경은 수동으로 활성화한다.

## B. 의존성 / import / GPU 확인

```bash
python3 -m pip check

python3 - <<'PY'
import dsrl
import gym
import gymnasium
import safety_gymnasium
import bullet_safety_gym
print("DSRL IMPORT PASS")
PY

python3 - <<'PY'
import jax
print(jax.devices())
print(jax.default_backend())
assert jax.default_backend() == "gpu"
PY
```

검증 결과: `No broken requirements found.`, `DSRL IMPORT PASS`,
`[CudaDevice(id=0)]`, `gpu`. GPU 0은 NVIDIA TITAN RTX다.

## C. Unit test

```bash
python3 -m pytest tests -q
```

검증 결과: **12 passed**. TensorFlow Probability의 JAX API deprecation
warning은 남아 있지만 테스트는 통과한다.

## D. CarRun 1-step smoke

기존 `~/datasets/dsrl/SafetyCarRun-v0-40-651.hdf5`를 읽어 network width 8로
1 update만 실행한다. 아래 삭제 명령은 이전 임시 smoke 출력만 지운다.

```bash
rm -rf /tmp/safe-uhm-smoke
python3 benchmarks/dsrl/train.py --task OfflineCarRun-v0 --agent safe_uhm --steps 1 --hidden-dim 8 --output /tmp/safe-uhm-smoke
test -f /tmp/safe-uhm-smoke/run.json
```

검증 결과: `run.json`과 `params_1.pkl` 생성.

## E. Checkpoint evaluate

```bash
python3 benchmarks/dsrl/evaluate.py --run /tmp/safe-uhm-smoke --episodes 2
```

검증 결과: checkpoint 복원 후 2개 episode를 완료하고 `episodes`,
`reward_mean`, `cost_mean`, `budget_satisfaction`을 JSON으로 출력한다.
이 smoke는 실행환경 검증이며 학습 성능을 검증하는 benchmark가 아니다.

## F. 의존성 파일과 서버 경로

- [`requirements-dsrl.txt`](requirements-dsrl.txt): 검증된 Safe-UHM + DSRL
  직접 의존성과 주요 runtime pin. [`environment.yml`](environment.yml)도
  `safe-uhm-dsrl`용이며 기존 `~/repos/DSRL` checkout을 참조한다.
- DSRL revision: `71064f21976f59c8f7139d00f1294963a1558369`.
  `setup.py`에 누락된 필수 import인 `h5py`와 `tqdm`을 명시했다.
  이번 복구에서 추가 설치한 패키지는 `tqdm==4.67.1` 하나다.
  `gymnasium`도 DSRL이 직접 import하므로 명시적으로 기록했다.
  선택적 dataset 시각화에만 필요한 `matplotlib`은 설치하지 않았다.
- [`requirements-ogbench.txt`](requirements-ogbench.txt): original UHM /
  OGBench용 별도 환경 명세. 이번 작업에서 설치하거나 실행 검증하지 않았다.
  OGBench의 MuJoCo 요구사항은 DSRL의 `mujoco==2.3.0`과 충돌하므로
  두 파일을 같은 환경에 설치하지 않는다. `main.py`는 OGBench 환경용이다.
- [`requirements.txt`](requirements.txt)는 DSRL 기본 환경을 가리킨다.
  [`requirements-repro.txt`](requirements-repro.txt)는 deprecated된 DSRL
  compatibility alias이며 더 이상 OGBench를 함께 설치하지 않는다.
- Gym의 NumPy 2 관련 유지보수 경고가 출력되지만 위 import와 CarRun
  학습 / 평가는 현재 고정 버전으로 통과한다. 다른 DSRL task는 검증하지 않았다.
- 메인 repo: `~/safe-uhm`; support repos: `~/repos/{UHM,DSRL,OSRL,Stage-Wise-CMORL,IsaacGymEnvs}`.
- dataset: `~/datasets/dsrl`, `~/datasets/go1_sideflip/safety_rich_final_0820`.
- 과거 benchmark evidence: `~/repro/dsrl_safeuhm_overnight_0905`.
  Migration 기록: `~/migration`.

`train.py --output DIR`가 output directory를 정한다. `DIR/run.json`에는
task, seed, architecture, threshold semantics가 기록되고,
`DIR/params_<steps>.pkl`은 평가 checkpoint다. `/tmp/safe-uhm-smoke`는
임시 산출물이며 repository에 commit하지 않는다.
