
<h1 align="center">
Offline Reinforcement Learning  <br> with Universal Horizon Models
</h1>

<h3 align="center"><a href="">Paper</a> | <a href="https://rllab-snu.github.io/projects/UHM/">Project Page</a></h3>
<div align="center">
</div>

<p align="center">
Official Github repository for <b>"Offline Reinforcement Learning with Universal Horizon Models"</b>.
<br>
ICML 2026
<br>
<br>
<br>
</p>

<p align="center">
  <img src="assets/uhm_figure.png" width="80%">
</p>

## Overview
The Universal Horizon Model (UHM) is a general framework for future-predictive models, enabling efficient value learning in offline RL.

## Installation
Our codebase requires Python 3.9+ and is based on JAX. To install the necessary dependencies, run the following commands:
```
pip install -r requirements.txt
```

## Usage
The main implementation of UHM is in agents/uhm.py, and our implementations of additional baselines (DTD($\lambda$), MBDTD($\lambda$), GHM) can also be found in the same directory:
```
# for UHM
python main.py --agent=agents/uhm.py --env_name=antmaze-large-navigate-singletask-task1-v0
# for DTD($\lambda$)
python main.py --agent=agents/rebrac_1.py --env_name=antmaze-large-navigate-singletask-task1-v0
# for MBTD($\lambda$)
python main.py --agent=agents/uhm_1.py --env_name=antmaze-large-navigate-singletask-task1-v0
# for GHM($\lambda$)
python main.py --agent=agents/tdft.py --env_name=antmaze-large-navigate-singletask-task1-v0
```

## Reproducing the main results
[`run.sh`](run.sh) provides the complete list of the exact command-line flags used to produce the main results in the paper.

## Acknowledgments
This codebase is implemented on the top of [Flow Q Learning](https://github.com/seohongpark/fql).
