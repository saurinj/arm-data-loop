from arm.validate import slower_than_needed, missed_target, unsafe_step, bad_timestamps
from arm.faults import duplicate_frame, idle_start, jump, truncate
from arm.expert import run_episode
from arm.recorder import episode_to_frames

L1=10
L2=10
FPS=10

def make_episode(target_xy=(10, 10)):
    states, ok = run_episode((0, 0), target_xy, L1, L2)
    return episode_to_frames(states, target_xy, 1, FPS)
    
def test_slower_than_needed():
    frames = make_episode()
    assert not slower_than_needed(frames)
    assert slower_than_needed(idle_start(frames))

def test_missed_target():
    frames = make_episode()
    assert not missed_target(frames, L1, L2)
    assert missed_target(truncate(frames), L1, L2)

def test_unsafe_step():
    frames = make_episode()
    assert not unsafe_step(frames)
    assert unsafe_step(jump(frames, 5))

def test_bad_timestamps():
    frames = make_episode()
    assert not bad_timestamps(frames)
    assert bad_timestamps(duplicate_frame(frames, 5))