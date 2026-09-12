# Running Safe-UHM

## A. 환경 활성화

현재 apeach에서는 아래 두 줄을 사용한다. 두 번째 줄은 분리되어 있던
DSRL/h5py 설치를 연결하는 현재 서버 전용 compatibility path다.

```bash
source /disk2/intern26_gp_mdj/miniconda3/etc/profile.d/conda.sh && conda activate /disk2/intern26_gp_mdj/conda_envs/uhm
export DSRL_DATASET_DIR=/disk2/intern26_gp_mdj/datasets/dsrl PYTHONPATH=/disk2/intern26_gp_mdj/conda_envs/uhm/lib/python3.10/site-packages:/disk2/intern26_gp_mdj/repro/dsrl_safeuhm_pilot_0904/.venv_osrl/lib/python3.10/site-packages:/disk2/intern26_gp_mdj/repos/DSRL WANDB_MODE=offline JAX_PLATFORMS=cpu
```

새 환경에서는 `requirements-repro.txt`를 설치한 뒤 DSRL checkout을
editable install하면 compatibility `PYTHONPATH`가 필요 없다.

## B. Unit test

```bash
python3 -m pytest tests -q
```

## C. Original UHM smoke

원본 `main.py`와 `agents/uhm.py`의 import 및 실제 parser를 확인한다.
Baseline `main.py`는 W&B online mode를 명시하므로, 학습 실행에는 W&B
로그인과 OGBench dataset이 별도로 필요하다.

```bash
python3 main.py --helpshort
```

## D. Safe-UHM DSRL smoke

Frozen CarRun dataset으로 network width 8, 1 update만 실행한다.

```bash
python3 benchmarks/dsrl/train.py --task OfflineCarRun-v0 --agent safe_uhm --steps 1 --hidden-dim 8 --output /tmp/safe-uhm-smoke
```

## E. Safe-UHM DSRL train

아래는 100k reproduction 형태다. 일상적인 code review 중에는 실행하지
않는다. 50k run은 `--steps 50000`만 바꾼다.

```bash
python3 benchmarks/dsrl/train.py --task OfflineCarRun-v0 --agent safe_uhm --steps 100000 --seed 0 --official-cost-budget 10 --horizon 200 --hidden-dim 256 --output outputs/carrun-safe-uhm-s0
```

## F. Checkpoint evaluate

`--run`은 `run.json`과 `params_<steps>.pkl`이 함께 있는 training output이다.

```bash
python3 benchmarks/dsrl/evaluate.py --run outputs/carrun-safe-uhm-s0 --episodes 40
```

## G. 결과 저장 위치

- `train.py --output DIR`가 정확한 output directory를 정한다.
- `DIR/run.json`에는 task, seed, architecture, threshold semantics가 기록된다.
- `DIR/params_<steps>.pkl`은 평가에 쓰는 checkpoint다.
- `evaluate.py`는 reward mean, cost mean, budget satisfaction을 stdout에 출력한다.
- `/tmp/...` smoke output은 임시 산출물이며 repository에 commit하지 않는다.
