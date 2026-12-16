# Episodic-Memory-in-RL
An exploration into different episodic memory approaches for AI, evaluated through the lens of Reinforcement Learning.

- [Training contracts](docs/training_contracts.md): how data, model, trainer and synthetic gradients fit together. Read it before changing any of them.
- [Synthetic gradients log](docs/synthetic_gradients_log.md): design, experiments and results.

Run an experiment with `uv run run_experiment.py experiments.tmaze --index 0`, and the tests with `uv run pytest`.

Results from before the training refactor (2026-12-16) are reproduced from git tag `pre-training-refactor`.


# Citations
Decision Transformer - Lili Chen et al. (https://arxiv.org/abs/2106.01345) 
Recurrent Action Transformer with Memory - Egor Cherepanov et al. (https://arxiv.org/abs/2306.09459)
External Layer Memory with Update/Rewrite - Egor Cherepanov et al. (https://arxiv.org/abs/2510.07151)
TTT - Yu Sun et al. (https://arxiv.org/abs/2407.04620)
Titans - Ali Behrouz et al. (https://arxiv.org/abs/2501.00663)
Decision Titan - Jude Waide and Robert Lieck (https://arxiv.org/abs/2610.01513)
