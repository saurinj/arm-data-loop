# arm-data-loop

A small, from-scratch version of the **robot-learning data loop** —
collect demonstrations → build a dataset → train a policy → evaluate it —
on a simulated 2-joint arm, in plain Python/NumPy.

The goal is not a fancy model. It's the infrastructure around one:
clean episode data, automated checks, and honest evaluation.

![Four test poses of the 2-joint arm](docs/arm_poses.png)

## Status

| Stage | What | Status |
|---|---|---|
| 1 | Forward kinematics (joint angles → hand position) + tests | ✅ Done |
| 2 | Scripted expert (inverse kinematics) that reaches targets | Planned |
| 3 | Record demonstrations as episodes (LeRobot-style layout) | Planned |
| 4 | Train a small policy: observation → action | Planned |
| 5 | Evaluation: hard-scenario suite, unsafe-behavior flags, success rate with confidence interval | Planned |
| 6 | Randomization: link lengths, sensor noise, target shifts | Planned |

## Layout

```
arm/        importable code (kinematics, later: expert, policy)
scripts/    things you run (plot, later: collect, train, evaluate)
tests/      pytest checks
data/       recorded episodes (not committed)
docs/       images for this README
```

## Run it

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m pytest -v          # run the tests
python -m scripts.plot_arm   # draw the test poses
```

Run commands from the repo root (`-m` lets scripts find the `arm` package).