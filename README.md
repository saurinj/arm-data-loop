# arm-data-loop
![tests](https://github.com/saurinj/arm-data-loop/actions/workflows/tests.yml/badge.svg)

A small, from-scratch version of the **robot-learning data loop** —
collect demonstrations → build a dataset → train a policy → evaluate it —
on a simulated 2-joint arm, in plain Python/NumPy.

The goal is not a fancy model. It's the infrastructure around one:
clean episode data, automated checks, and honest evaluation.

![Four test poses of the 2-joint arm](docs/arm_poses.png)

Interactive IK explainer: download and open [`docs/two_link_arm_inverse_kinematics.html`](docs/two_link_arm_inverse_kinematics.html) in a browser. Click a target to see both solutions with every intermediate value.

## Status

| Stage | What | Status |
|---|---|---|
| 1 | Forward kinematics (joint angles → hand position) + tests | ✅ Done |
| 2 | Inverse kinematics + scripted expert (nearest IK solution, ≤ 5° joint steps) + tests | ✅ Done |
| 3 | Record demonstrations as episodes (LeRobot-style layout) | ✅ Done |
| 3b | Validate episodes before training (checks proven on a public dataset — see below) · 4 checks + planted faults, scored | ✅ Done |
| 4 | Train a small policy: observation → action · trains on 160 episodes, validated on 40 held-out episodes · driving test next | In progress |
| 5 | Evaluation: hard-scenario suite, unsafe-behavior flags, success rate with confidence interval | Planned |
| 6 | Randomization: link lengths, sensor noise, target shifts | Planned |

## Recorded dataset

`python -m scripts.record` runs the scripted expert on 200 random reachable
targets (seed 42) and saves `data/arm_demos.npz`: 3,873 frames at 10 fps,
one flat table like a LeRobot dataset.

| Column | Shape | Meaning |
|---|---|---|
| `episode_index`, `frame_index`, `timestamp` | (N,) | where the frame sits |
| `state` | (N, 2) | joint angles now (degrees) — observation |
| `target` | (N, 2) | point to reach (x, y) — observation |
| `action` | (N, 2) | joint angles the expert moved to next — what the policy learns |
| `success` | (episodes,) | did the episode reach the target |

Contract (tested): each frame's `action` is the next frame's `state`.

## Validation: does the validator actually work?

A validator that flags nothing on clean data proves nothing — it could be broken.
So `python -m scripts.validate` plants known faults in a copy of the 200 episodes
(seeded), runs every check on all of them, and scores the result against the answer key.

| Planted fault | Real-world cause | Check | Caught |
|---|---|---|---|
| `truncate` — last 3 frames cut | recording stopped early | `missed_target` — final hand error > 0.1 | 3/3 |
| `idle_start` — 20 still frames first | operator waited before moving | `slower_than_needed` — more frames than the move needs | 3/3 |
| `jump` — one joint spikes 30° | sensor glitch, jerky motion | `unsafe_step` — any joint step > 5° | 3/3 |
| `duplicate_frame` — a frame logged twice | logging bug | `bad_timestamps` — gaps ≠ 1/fps | 3/3 |

**False alarms: 0 of 188 clean episodes.** Each fault trips only its own check;
same result with other seeds.

What the scoring caught along the way:
- `bad_timestamps` was first written inverted — it flagged all 200 clean episodes and
  passed the broken one. Unit tests with both a clean and a faulted case now pin it.
- A first length check (> 1.5 × median, as in the LeRobot notebook) gave **15 false
  alarms**: long moves are legitimately long. Replaced by a check based on how the arm
  can physically move (≤ 5° per frame → fewest frames needed): every clean episode
  matches it exactly, so **0 false alarms**. Trade-off: this only works because the
  expert's speed limit is known; with human demos, the median rule is what's left.
- `missed_target` recomputes the final hand position from the frames instead of
  trusting the recorder's `success` flag — a truncated episode still claims success.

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
arm/        importable code (kinematics, expert, recorder, validate, faults, policy)
scripts/    things you run (plot, record, validate, train; later: evaluate)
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
python -m scripts.record     # record 200 demo episodes to data/
python -m scripts.validate   # plant faults and score the validator
python -m scripts.train      # train the policy → data/policy.pt (needs requirements-train.txt)
```

Training needs PyTorch: `pip install -r requirements-train.txt` (torch 2.2.2 + NumPy < 2;
2.2.2 is the last release with Intel-Mac wheels). The data pipeline and its tests run without it.

Run commands from the repo root (`-m` lets scripts find the `arm` package).