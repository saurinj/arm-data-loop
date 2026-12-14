# arm-data-loop
![tests](https://github.com/saurinj/arm-data-loop/actions/workflows/tests.yml/badge.svg)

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
| 3b | Validate episodes before training (checks proven on a public dataset — see below) | In progress |
| 4 | Train a small policy: observation → action | Planned |
| 5 | Evaluation: hard-scenario suite, unsafe-behavior flags, success rate with confidence interval | Planned |
| 6 | Randomization: link lengths, sensor noise, target shifts | Planned |

## Data-quality checks on a real dataset

Before building my own pipeline, I checked a public robot dataset for bad
demonstrations: [`lerobot/so101_sim_blue_cube`](https://huggingface.co/datasets/lerobot/so101_sim_blue_cube)
— a simulated SO-101 arm putting a cube in a box (200 episodes, 61,339 frames, ~30 fps).

Notebook: [`notebooks/lerobot_quality_checks.ipynb`](notebooks/lerobot_quality_checks.ipynb)
([open in Colab](https://colab.research.google.com/github/saurinj/arm-data-loop/blob/main/notebooks/lerobot_quality_checks.ipynb)
— needs `pip install 'lerobot[dataset]'`).

| Check | Flags | Confirmed by video |
|---|---|---|
| Episode length > 1.5× median (292 frames) | 10 | Slow ≠ bad: episode 2 succeeded after a ~5 s idle start |
| Missed grasp, v1 (fingers closed on nothing, any time after opening) | 29 | Mostly false alarms |
| Missed grasp, v2 (first grasp only) | 4 (episodes 6, 16, 32, 71) | 4 / 4 real misses, each recovered on a second grasp |

**What v1 got wrong:** it was tuned on one episode. It counted the gripper
closing on nothing *after* the cube was dropped, and it skipped grasps whose
close command was ~15 instead of ~4. v2 looks only at the first grasp, which
fixed both.

**What v2 still misses:** episode 5 is also a miss-then-recover, but v2 didn't
flag it. Next check: count grasp attempts per episode.

**Takeaway:** a check is a hypothesis. Measure its false alarms and misses on
real examples before trusting it. These checks become this repo's validation
step once the arm records its own episodes.

## Layout

```
arm/        importable code (kinematics, later: expert, policy)
scripts/    things you run (plot, later: collect, train, evaluate)
tests/      pytest checks
data/       recorded episodes (not committed)
docs/       images for this README
notebooks/  analysis notebooks (run in Colab)
```

## Run it

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m pytest -v          # run the tests
python -m scripts.plot_arm   # draw the test poses
```

Run commands from the repo root (`-m` lets scripts find the `arm` package).