"""Plant known faults in the recorded dataset and score the validator."""

import numpy as np

from arm import faults
from arm.validate import split_episodes, missed_target, slower_than_needed, unsafe_step, bad_timestamps

L1, L2 = 10, 10
PER_FAULT = 3

FAULT_TYPES = ["truncate", "idle_start", "jump", "duplicate_frame"]

EXPECTED_CHECK = {
    "truncate": "missed_target",
    "idle_start": "slower_than_needed",
    "jump": "unsafe_step",
    "duplicate_frame": "bad_timestamps",
}

def run_checks(ep):
    """Return the names of every check that flags this episode."""
    checks = []
    if missed_target(ep, L1, L2):
        checks.append("missed_target")
    if slower_than_needed(ep):
        checks.append("slower_than_needed")
    if unsafe_step(ep):
        checks.append("unsafe_step")
    if bad_timestamps(ep):
        checks.append("bad_timestamps")
    return checks


def plant_faults(episodes, rng):
    """Break PER_FAULT episodes per fault type. Return (episodes, answer_key).

    answer_key maps episode position → fault name, e.g. {17: "truncate", 42: "jump"}.
    """
    
    answer_key = {}
    candidates = [pos for pos, ep in enumerate(episodes) if len(ep["frame_index"]) >= 6]
    picks = rng.choice(candidates, size=len(FAULT_TYPES) * PER_FAULT, replace=False)

    for group, fault_name in enumerate(FAULT_TYPES):
        for pos in picks[group * PER_FAULT:(group + 1) * PER_FAULT]:
            ep = episodes[pos]
            mid = len(ep["frame_index"]) // 2
            if fault_name == "truncate":
                episodes[pos] = faults.truncate(ep)
            elif fault_name == "jump":
                episodes[pos] = faults.jump(ep, mid)
            elif fault_name == "idle_start":
                episodes[pos] = faults.idle_start(ep)
            elif fault_name == "duplicate_frame":
                episodes[pos] = faults.duplicate_frame(ep, mid)
            answer_key[int(pos)] = fault_name
    return episodes, answer_key


def main(path="data/arm_demos.npz", seed=0):
    episodes = list(split_episodes(np.load(path)))
    episodes, answer_key = plant_faults(episodes, np.random.default_rng(seed))
    # run checks on every episode, then print the score
    results = {ep_idx: run_checks(ep) for ep_idx, ep in enumerate(episodes)}

    for fault_name in FAULT_TYPES:
        positions = [pos for pos, name in answer_key.items() if name == fault_name]
        caught = sum(1 for pos in positions if EXPECTED_CHECK[fault_name] in results[pos])
        print(f"{fault_name:16} → {EXPECTED_CHECK[fault_name]:19} {caught}/{len(positions)} caught")
    print(f"Answer key: {answer_key}")

    false_alarms = sum(1 for ep_idx, flags in results.items() if ep_idx not in answer_key and flags)
    clean = len(episodes) - len(answer_key)
    print(f"False alarms: {false_alarms}/{clean} clean episodes")


if __name__ == "__main__":
    main()