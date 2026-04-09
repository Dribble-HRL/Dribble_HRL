# ⚽ Dribble-HRL

<p align="center">
  <strong>Official implementation of</strong><br>
  <em>Dynamic Legged Ball Manipulation on Rugged Terrains with Hierarchical Reinforcement Learning</em>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2504.14989">📝 Paper</a>
  &nbsp;|&nbsp;
  <a href="https://dribble-hrl.github.io/">🌐 Website</a>
  &nbsp;|&nbsp;
  <a href="https://youtu.be/4sewohsXct8">🎬 Video</a>
</p>

## Overview


The project focuses on legged ball manipulation over rugged terrain with a hierarchical reinforcement learning pipeline built on Isaac Gym.

## Installation

### 1. Create a conda environment

```bash
conda create -n Dribble-HRL python=3.8
conda activate Dribble-HRL
```

### 2. Install Isaac Gym

Download Isaac Gym from the [official website](https://developer.nvidia.com/isaac-gym) and complete its installation before installing this repository.

### 3. Install Dribble-HRL and dependencies

```bash
pip install -e .
cd algo
pip install -e .
```

### 4. Optional utilities

```bash
pip install tensorboard
```

## Usage

### Train

```bash
cd scripts
python high_level_policy.py
```

To inspect available runtime options:

```bash
python high_level_policy.py --help
```

### Evaluate / Play

```bash
cd scripts
python play.py
```

To inspect available runtime options:

```bash
python play.py --help
```

## TODO

- [ ] Release cleaned training and evaluation code
- [ ] Upload pretrained checkpoints

## Acknowledgement

The Isaac Gym environment implementation is largely borrowed from [DribbleBot](https://github.com/Improbable-AI/dribblebot).
The PPO implementation is based on [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
We thank the authors and maintainers of these projects for their contributions to the open-source community.
