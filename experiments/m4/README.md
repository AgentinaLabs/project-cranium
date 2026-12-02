# M4 PPO Experiments

## Synthetic-only prototype

`train_ppo_mock.py` and `simulated_environment.py` train and evaluate the initial PPO controller using a seeded Bernoulli task simulator and simulator-only success oracle. Results belong to the synthetic environment and must not be presented as real LLM task-quality evidence.

## Explicitly gated live-task bridge

`train_ppo_live.py` connects real gateway episodes to the independent M5 answerability labels, resource metrics, an explicitly supplied reward profile, and the current in-memory on-policy PPO rollout. It is an engineering pilot, not a validated real-task training recipe. The 12 constructed M5 tasks are narrow; task-only reference scalarization is included only as a baseline. Provider cost scalarization remains disabled until exact per-episode cost reconciliation is available.

See `docs/engineering/m4_live_ppo_training.md` before use. The runner requires both `--confirm-live-run` and `--acknowledge-narrow-task-set`, a local provider key, exact model ID, explicit task IDs/reward profile and a caller-specified worst-case request cap. It writes no candidate checkpoint unless an eligible PPO update occurs.

No live-task training has been executed in the current working copy.
