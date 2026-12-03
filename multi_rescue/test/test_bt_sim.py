"""End-to-end checks of the behaviour tree in the offline simulator.

Needs py_trees (``sudo apt install ros-humble-py-trees`` or
``pip install py_trees==2.2.*``); skipped otherwise.
"""

import math

import pytest

py_trees = pytest.importorskip("py_trees")

from multi_rescue.bt.config import RescueConfig  # noqa: E402
from multi_rescue.bt.interfaces import GoalStatus  # noqa: E402
from multi_rescue.bt.tree import create_tree  # noqa: E402
from multi_rescue.sim.house import SPAWNS, VICTIM  # noqa: E402
from multi_rescue.sim.kinematic_sim import SimRobotIO, SimWorld, run_mission  # noqa: E402


@pytest.mark.parametrize(
    "victim,robots",
    [
        (VICTIM, SPAWNS),                                                   # assignment setup
        ((-6.3, 2.0), {"tb3_0": SPAWNS["tb3_1"], "tb3_1": SPAWNS["tb3_0"]}),  # other wing, swapped spawns
    ],
)
def test_mission_succeeds_within_timeout(victim, robots):
    summary, world, _ = run_mission(seed=3, victim=victim, robots=robots)
    assert summary["state"] == "SUCCEEDED", summary
    assert summary["time_to_success_s"] < 300
    assert all(d <= 2.0 for d in summary["final_distance_to_victim_m"].values())
    assert summary["victim_estimate_error_m"] < 0.5
    # the finder called the other robot, which then came over
    assert any("calling teammates" in e[2] for e in world.events)


def _build(world):
    trees = {}
    ids = list(world.robots)
    for rid in ids:
        cfg = RescueConfig(robot_id=rid, teammates=[o for o in ids if o != rid])
        io = SimRobotIO(world, rid)
        root, _ = create_tree(cfg, io)
        t = py_trees.trees.BehaviourTree(root)
        t.setup(timeout=1.0)
        trees[rid] = (t, io)
    return trees


def _run(world, trees, seconds, dt=0.1):
    end = world.t + seconds
    while world.t < end:
        world.step(dt)
        for t, _ in trees.values():
            t.tick()


RESPONDING = ("OBSERVING_VICTIM", "APPROACHING_VICTIM", "CONFIRMING", "AT_VICTIM")


def _bb(rid, key):
    return py_trees.blackboard.Blackboard.storage[f"/{rid}/{key}"]


def test_teammate_call_preempts_exploration():
    py_trees.blackboard.Blackboard.clear()
    # victim far from both robots and out of sight: nobody sees it for a while
    world = SimWorld(victim=(6.1, -4.4), seed=0)
    trees = _build(world)
    _run(world, trees, 12.0)
    assert _bb("tb3_1", "mode") in ("EXPLORING", "SWEEPING", "VISUAL_SEARCH")
    explore_goal = world.robots["tb3_1"].nav.latest_nav
    # tb3_0 "sees" the victim: inject a detection into its camera stream
    from multi_rescue.bt.interfaces import Detection

    world.robots["tb3_0"].detections.append(Detection(6.1, -4.4, 5.0, 0.9, world.t))
    _run(world, trees, 1.0)
    assert _bb("tb3_0", "mode") in RESPONDING              # finder reacts at once...
    assert _bb("tb3_0", "last_call_pos") is None          # ...but one detection is not enough to call
    assert _bb("tb3_1", "mode") not in RESPONDING
    world.robots["tb3_0"].detections.append(Detection(6.12, -4.38, 4.8, 0.9, world.t))
    _run(world, trees, 1.0)
    assert _bb("tb3_0", "last_call_pos") is not None      # debounced call went out on /victim_found
    assert _bb("tb3_1", "called_by") == ["tb3_0"]          # Read Topic -> Check BB on the responder
    assert _bb("tb3_1", "mode") in RESPONDING              # came because it was called
    assert _bb("tb3_1", "victim").first_source == "tb3_0"
    new_goal = world.robots["tb3_1"].nav.latest_nav
    assert new_goal != explore_goal
    for _ in range(300):  # slots are chosen once each robot has looked (Localise Victim)
        slot0, slot1 = _bb("tb3_0", "approach_slot"), _bb("tb3_1", "approach_slot")
        if slot0 is not None and slot1 is not None:
            break
        _run(world, trees, 0.1)
    assert slot0 is not None and slot1 is not None
    assert math.hypot(slot0.x - slot1.x, slot0.y - slot1.y) >= 0.9   # different spots
    # exploration goal was superseded, not left running
    assert world.robots["tb3_1"].nav.status[explore_goal] in (GoalStatus.CANCELED, GoalStatus.SUCCEEDED)


def test_timeout_halts_robots():
    summary, world, trees = run_mission(seed=0, victim=(6.1, -4.4), timeout=10.0, linger=1.0)
    assert summary["state"] == "TIMED_OUT"
    for rid in trees:
        assert _bb(rid, "mode") == "DONE"
        assert world.robots[rid].nav.current is None


def test_handover_between_frontiers_does_not_cancel():
    """Switching exploration targets must preempt the old goal by sending a
    new one (smooth), never by an explicit cancel that stops the robot."""
    py_trees.blackboard.Blackboard.clear()
    world = SimWorld(victim=(40.0, 40.0), seed=0)  # out of sight: pure exploration
    trees = _build(world)
    cancels = []
    for rid, (_, io) in trees.items():
        orig = io.cancel_goal

        def spy(gid, _orig=orig, _rid=rid):
            cancels.append((_rid, gid))
            _orig(gid)

        io.cancel_goal = spy
    _run(world, trees, 40.0)
    assert sum(1 for _ in world.robots["tb3_0"].nav.status) > 2  # several goals were sent
    assert cancels == []


def test_stale_slot_is_replaced_when_estimate_drifts():
    """Regression: a slot chosen for an early, far-range estimate must be
    replaced once the refined estimate puts it outside the release radius
    (otherwise NavigateToSlot 'succeeds' forever while AtVictim? fails)."""
    from multi_rescue.bt.interfaces import Detection
    from multi_rescue.core.approach import Slot

    py_trees.blackboard.Blackboard.clear()
    world = SimWorld(victim=(6.1, -4.4), seed=0)
    trees = _build(world)
    _run(world, trees, 3.0)
    world.robots["tb3_1"].detections.append(Detection(6.1, -4.4, 1.0, 0.9, world.t))
    _run(world, trees, 0.3)
    est = _bb("tb3_1", "victim").estimate
    stale = Slot(est[0], est[1] + 1.7, -math.pi / 2, 0.0)
    py_trees.blackboard.Blackboard.storage["/tb3_1/approach_slot"] = stale
    py_trees.blackboard.Blackboard.storage["/tb3_1/slot_victim_ref"] = est  # estimate "unchanged"
    _run(world, trees, 0.2)
    slot = _bb("tb3_1", "approach_slot")
    assert slot is not stale
    assert math.hypot(slot.x - est[0], slot.y - est[1]) <= RescueConfig().victim.release_radius - 0.15


def test_responder_confirms_and_reports_back():
    """Full call / answer loop: the responder's own camera confirms the victim
    and it publishes /victim_confirmed, which the finder receives."""
    summary, world, trees = run_mission(seed=3)
    assert summary["state"] == "SUCCEEDED"
    finder = world.judge.result.first_reporter
    responder = next(r for r in world.robots if r != finder)
    assert _bb(responder, "called_by") == [finder]
    assert _bb(responder, "confirmed") and _bb(responder, "confirm_reported")
    assert _bb(finder, "confirmed_by") == [responder]
    assert any(e[1] == responder and "/victim_confirmed" in e[2] for e in world.events)
