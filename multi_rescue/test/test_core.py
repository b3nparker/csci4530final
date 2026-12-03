"""Unit tests for the ROS-free core (run with plain ``pytest``)."""

import math

import numpy as np
import pytest

from multi_rescue.core.approach import ApproachParams, choose_slot
from multi_rescue.core.coverage import SEEN, camera_footprint, update_coverage
from multi_rescue.core.frontiers import (
    BlacklistEntry,
    ExploreParams,
    FrontierPlanner,
    PlanningGrid,
    Teammate,
    frontier_mask,
)
from multi_rescue.core.grid import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    GridMap,
    Pose2D,
    box_sum,
    compose,
    dilate,
    downsample,
    geodesic_distance,
    inverse,
    line_of_sight,
)
from multi_rescue.core.merge import GridCanvas, alignment_from_spawn, fuse, merge_maps
from multi_rescue.core.victim import Observation, VictimEstimator
from multi_rescue.sim.house import SPAWNS, VICTIM, make_house


def corridor(res=0.1):
    """10 m x 3 m: left half known free, right half unknown, walls around."""
    data = np.full((30, 100), UNKNOWN, dtype=np.int8)
    data[:, :50] = FREE
    data[0, :] = OCCUPIED
    data[-1, :] = OCCUPIED
    data[:, 0] = OCCUPIED
    return GridMap(data, res, 0.0, 0.0)


# ------------------------------------------------------------------- grid
def test_pose_compose_inverse_roundtrip():
    a = Pose2D(1.0, -2.0, 0.7)
    b = Pose2D(0.3, 0.4, -1.2)
    ab = compose(a, b)
    back = compose(inverse(a), ab)
    assert back.x == pytest.approx(b.x) and back.y == pytest.approx(b.y) and back.yaw == pytest.approx(b.yaw)


def test_world_cell_roundtrip():
    g = corridor()
    r, c = g.world_to_cell(2.34, 1.07)
    x, y = g.cell_to_world(r, c)
    assert abs(x - 2.34) <= g.resolution / 2 + 1e-9 and abs(y - 1.07) <= g.resolution / 2 + 1e-9


def test_dilate_and_box_sum():
    m = np.zeros((9, 9), dtype=bool)
    m[4, 4] = True
    d = dilate(m, 2)
    assert d[4, 6] and d[6, 4] and not d[6, 6]
    s = box_sum(np.ones((5, 5)), 1)
    assert s[2, 2] == 9 and s[0, 0] == 4


def test_geodesic_goes_around_wall():
    passable = np.ones((20, 20), dtype=bool)
    passable[0:15, 10] = False  # wall with a gap at the bottom rows 15..19
    d = geodesic_distance(passable, [(0, 0)])
    assert math.isfinite(d[0, 19])
    # octile detour via the gap at (15, 10): 10*sqrt2+5 + 9*sqrt2+6 ~= 37.9 vs 19 straight
    assert d[0, 19] == pytest.approx(19 * math.sqrt(2) + 11, abs=1e-6)
    passable[:, 10] = False
    d = geodesic_distance(passable, [(0, 0)])
    assert math.isinf(d[0, 19])


def test_downsample_keeps_obstacles():
    g = corridor(0.05)
    g.data[10, 10] = OCCUPIED
    c = downsample(g, 2)
    assert c.resolution == pytest.approx(0.1)
    assert c.data[5, 5] == OCCUPIED


def test_line_of_sight():
    g = corridor()
    assert line_of_sight(g, 0.5, 1.5, 4.5, 1.5)
    g.data[10:20, 30] = OCCUPIED
    assert not line_of_sight(g, 0.5, 1.5, 4.5, 1.5)


# ------------------------------------------------------------------ merge
def test_alignment_handles_both_odom_conventions():
    spawn = Pose2D(-2.5, 3.5, 0.3)
    # world-referenced odometry (gazebo_ros_diff_drive default): odom == world
    world_odom = alignment_from_spawn(spawn, spawn)
    assert (world_odom.x, world_odom.y, world_odom.yaw) == pytest.approx((0, 0, 0), abs=1e-9)
    # encoder odometry: odom starts at the spawn pose
    enc = alignment_from_spawn(spawn, Pose2D(0, 0, 0))
    assert (enc.x, enc.y, enc.yaw) == pytest.approx((spawn.x, spawn.y, spawn.yaw))


def test_fuse_rules():
    a = np.array([[UNKNOWN, FREE, FREE, OCCUPIED]], dtype=np.int8)
    b = np.array([[UNKNOWN, UNKNOWN, OCCUPIED, FREE]], dtype=np.int8)
    assert fuse([a, b]).tolist() == [[UNKNOWN, FREE, OCCUPIED, OCCUPIED]]


def test_merge_two_offset_maps_into_world_frame():
    truth = make_house(0.05)
    # robot A mapped the west half in a frame shifted by its spawn pose,
    # robot B the east half in a frame rotated by 90 degrees.
    tf_a = Pose2D(-2.5, 3.5, 0.0)
    tf_b = Pose2D(3.0, -1.0, math.pi / 2)

    def local_copy(tf, xmin, xmax):
        # build a local grid that, transformed by tf, reproduces truth for xmin<=x<xmax
        res = truth.resolution
        size = 400
        data = np.full((size, size), UNKNOWN, dtype=np.int8)
        loc = GridMap(data, res, -10.0, -10.0)
        rows, cols = np.mgrid[0:size, 0:size]
        lx, ly = loc.cell_to_world(rows, cols)
        c, s = math.cos(tf.yaw), math.sin(tf.yaw)
        wx = tf.x + c * lx - s * ly
        wy = tf.y + s * lx + c * ly
        tc = np.floor((wx - truth.origin_x) / res).astype(int)
        tr = np.floor((wy - truth.origin_y) / res).astype(int)
        ok = (tr >= 0) & (tr < truth.height) & (tc >= 0) & (tc < truth.width) & (wx >= xmin) & (wx < xmax)
        data[ok] = truth.data[tr[ok], tc[ok]]
        return loc

    la = local_copy(tf_a, -8, 0.5)
    lb = local_copy(tf_b, 0.5, 8)
    canvas = GridCanvas(0.05, pad=2.0)
    merged = merge_maps(canvas, {"a": (la, tf_a), "b": (lb, tf_b)})
    # sample points across the house must match ground truth
    rng = np.random.default_rng(0)
    pts = rng.uniform([-7.3, -5.3], [7.3, 5.3], size=(400, 2))
    agree = sum(merged.value_at(x, y) == truth.value_at(x, y) for x, y in pts)
    assert agree / len(pts) > 0.97
    assert merged.value_at(*VICTIM) == FREE


def test_canvas_growth_preserves_layers():
    canvas = GridCanvas(0.05, pad=1.0)
    canvas.add_layer("cov", 0)
    canvas.ensure_bounds(0, 0, 1, 1)
    r, c = canvas.grid("cov").world_to_cell(0.52, 0.52)
    canvas.layers["cov"][r, c] = SEEN
    assert canvas.ensure_bounds(-3.3, -0.2, 4.1, 1.0)
    g = canvas.grid("cov")
    assert g.value_at(0.52, 0.52) == SEEN
    assert (g.data == SEEN).sum() == 1
    assert abs(canvas.origin_x / 0.05 - round(canvas.origin_x / 0.05)) < 1e-6
    assert not canvas.ensure_bounds(-1, 0, 1, 1)


# --------------------------------------------------------------- coverage
def test_camera_footprint_is_occluded_by_walls():
    g = corridor()
    g.data[:, 30] = OCCUPIED  # wall at x = 3.0
    fp = camera_footprint(g, Pose2D(1.0, 1.5, 0.0), fov=1.03, max_range=5.0)
    assert fp[15, 20]          # 1 m ahead
    assert fp[15, 30]          # wall face itself visible
    assert not fp[15, 35]      # behind the wall
    assert not fp[15, 5]       # behind the camera
    cov = np.zeros(g.data.shape, dtype=np.int8)
    fp, first = update_coverage(cov, g, Pose2D(1.0, 1.5, 0.0), 1.03, 5.0)
    assert first > 0 and cov[15, 20] == 1
    # staying in view is one visit, not one per update
    fp, first = update_coverage(cov, g, Pose2D(1.0, 1.5, 0.0), 1.03, 5.0, previous=fp)
    assert first == 0 and cov[15, 20] == 1
    # looking away and back is a second visit
    fp, _ = update_coverage(cov, g, Pose2D(1.0, 1.5, math.pi), 1.03, 5.0, previous=fp)
    update_coverage(cov, g, Pose2D(1.0, 1.5, 0.0), 1.03, 5.0, previous=fp)
    assert cov[15, 20] == 2


def test_camera_useful_view_excludes_close_range():
    g = corridor()
    fp = camera_footprint(g, Pose2D(1.0, 1.5, 0.0), fov=1.03, max_range=5.0, min_range=2.5)
    assert not fp[15, 20]      # 1 m ahead: too close for a low camera to detect a person
    assert fp[15, 40]          # 3 m ahead


def test_visual_targets_are_vantage_points_and_levels_reopen_search():
    truth = make_house(0.05)
    pose = Pose2D(-2.0, -0.5, 0.0)
    cov = GridMap(np.zeros(truth.data.shape, dtype=np.int8), 0.05, truth.origin_x, truth.origin_y)
    cands = FrontierPlanner().evaluate(truth, pose, coverage=cov)
    assert cands and all(c.kind == "visual" and c.focus is not None for c in cands)
    for c in cands[:5]:
        d = math.hypot(c.x - c.focus[0], c.y - c.focus[1])
        assert 2.8 - 0.1 <= d <= 4.0 + 0.1
        assert line_of_sight(truth, c.x, c.y, *c.focus)
    cov.data[:] = 1  # everything seen once
    assert FrontierPlanner().evaluate(truth, pose, coverage=cov, level=1) == []
    assert FrontierPlanner().evaluate(truth, pose, coverage=cov, level=2)  # second pass


# -------------------------------------------------------------- frontiers
def test_frontier_mask_on_corridor():
    g = corridor()
    fm = frontier_mask(g)
    cols = np.nonzero(fm)[1]
    assert set(cols) == {49}


def test_planner_picks_reachable_frontier():
    g = corridor()
    planner = FrontierPlanner(ExploreParams())
    best = planner.best(g, Pose2D(1.0, 1.5, 0.0))
    assert best is not None and best.kind == "frontier"
    assert best.x == pytest.approx(4.95, abs=0.15)
    assert 3.0 < best.distance < 5.0


def test_planner_ignores_frontier_behind_wall():
    g = corridor()
    g.data[:, 20] = OCCUPIED  # seal the robot in x < 2
    assert FrontierPlanner().best(g, Pose2D(1.0, 1.5, 0.0)) is None


def test_blacklist_and_coordination():
    data = np.full((40, 100), UNKNOWN, dtype=np.int8)
    data[15:25, 10:90] = FREE  # free strip in the middle, frontiers both ends + sides
    data[14, 10:90] = OCCUPIED
    data[25, 10:90] = OCCUPIED
    g = GridMap(data, 0.1, 0.0, 0.0)
    pose = Pose2D(5.0, 2.0, 0.0)
    planner = FrontierPlanner(ExploreParams(w_turn=0.0))
    cands = planner.evaluate(g, pose)
    assert len(cands) >= 2
    first = cands[0]
    # teammate already heading to that frontier -> pick the other end
    tm = Teammate("tb3_1", first.x, first.y + 0.1, goal=(first.x, first.y))
    second = planner.best(g, pose, teammates=[tm])
    assert math.hypot(second.x - first.x, second.y - first.y) > 3.0
    # blacklisting the best target also moves the choice
    bl = [BlacklistEntry(first.x, first.y, until=10.0)]
    third = planner.best(g, pose, blacklist=bl, now=0.0)
    assert math.hypot(third.x - first.x, third.y - first.y) > 0.5
    assert planner.best(g, pose, blacklist=bl, now=11.0).x == pytest.approx(first.x)


def test_visual_fallback_when_map_complete():
    truth = make_house(0.05)
    cov = GridMap(np.zeros(truth.data.shape, dtype=np.int8), 0.05, truth.origin_x, truth.origin_y)
    pose = Pose2D(-2.0, -0.5, 0.0)
    cands = FrontierPlanner().evaluate(truth, pose, coverage=cov)
    assert cands and all(c.kind == "visual" for c in cands)
    cov.data[:] = SEEN
    assert FrontierPlanner().evaluate(truth, pose, coverage=cov) == []


def test_planning_grid_distance_in_house():
    truth = make_house(0.05)
    pg = PlanningGrid(truth, Pose2D(*SPAWNS["tb3_1"]), ExploreParams())
    d = pg.distance_to(*VICTIM)
    straight = math.hypot(VICTIM[0] - SPAWNS["tb3_1"][0], VICTIM[1] - SPAWNS["tb3_1"][1])
    assert math.isfinite(d) and d > straight


# --------------------------------------------------------------- approach
def test_choose_slot_respects_walls_and_teammates():
    truth = make_house(0.05)
    robot = Pose2D(3.0, -3.0, 0.0)
    s1 = choose_slot(truth, VICTIM, robot)
    assert not s1.fallback
    assert 0.9 <= math.hypot(s1.x - VICTIM[0], s1.y - VICTIM[1]) <= 1.6
    assert line_of_sight(truth, s1.x, s1.y, *VICTIM)
    s2 = choose_slot(truth, VICTIM, robot, avoid=[(s1.x, s1.y)], params=ApproachParams())
    assert math.hypot(s2.x - s1.x, s2.y - s1.y) >= 0.9
    # yaw faces the victim
    assert math.cos(s1.yaw - math.atan2(VICTIM[1] - s1.y, VICTIM[0] - s1.x)) > 0.999


def test_choose_slot_without_map_falls_back_to_geometry():
    s = choose_slot(None, (0.0, 0.0), Pose2D(5.0, 0.0, 0.0))
    assert s.x > 0 and abs(s.y) < 1.0


# ----------------------------------------------------------------- victim
def test_victim_estimator_weights_close_observations():
    est = VictimEstimator()
    assert est.add(Observation(6.8, -4.0, 7.0, 1.0, "tb3_0"))
    assert est.add(Observation(6.15, -4.42, 1.2, 5.0, "tb3_1"))
    x, y = est.estimate
    assert math.hypot(x - 6.15, y - -4.42) < 0.05
    assert est.sources == {"tb3_0", "tb3_1"}
    assert est.first_source == "tb3_0"
    assert not est.add(Observation(-3.0, 2.0, 2.0, 6.0, "tb3_0"))  # far outlier
    assert est.rejected == 1


def test_victim_external_reports_replace_not_accumulate():
    est = VictimEstimator()
    for k in range(10):  # teammate re-broadcasts the same estimate
        assert est.set_external(Observation(6.6, -4.0, 4.0, float(k), "tb3_0"))
    assert len(est.external) == 1
    assert est.own_estimate is None and est.known
    est.add(Observation(6.1, -4.4, 1.0, 11.0, "tb3_1"))
    x, y = est.estimate
    # own close-range detection dominates the 4 m report
    assert math.hypot(x - 6.1, y - -4.4) < 0.08
    assert est.own_estimate == pytest.approx((6.1, -4.4))
    assert est.first_source == "tb3_0"


def test_swept_area_clears_teammate_ghost_but_not_walls():
    from multi_rescue.core.merge import clear_swept, mark_swept

    truth = make_house(0.05)
    merged = truth.data.copy()
    # robot B stood at (-2.0, -0.5); robot A's SLAM map recorded it as an obstacle
    r, c = truth.world_to_cell(-2.0, -0.5)
    merged[r - 3 : r + 4, c - 3 : c + 4] = OCCUPIED
    swept = np.zeros_like(merged)
    # B then drove 2 m east, staying >= 0.2 m from every wall
    mark_swept(swept, truth, (-2.0, -0.5), (0.0, -0.5), 0.15)
    out = clear_swept(merged, swept)
    assert out[r, c] == FREE
    assert (out[r - 2 : r + 3, c - 2 : c + 3] == FREE).all()
    assert (out[truth.occupied_mask()] == OCCUPIED).all()  # no real wall was erased


def test_merge_keeps_margin_around_far_victim():
    """Regression: the camera sees the victim beyond LiDAR range; the merged
    map must still cover it or Nav2 rejects the approach goal."""
    small = GridMap(np.zeros((20, 20), dtype=np.int8), 0.05, 0.0, 0.0)  # 1 m x 1 m known
    canvas = GridCanvas(0.05, pad=2.0)
    far_victim = (6.5, -4.0)
    merged = merge_maps(canvas, {"a": (small, Pose2D(0, 0, 0))}, keep_around=[far_victim], margin=2.0)
    r, c = merged.world_to_cell(*far_victim)
    assert merged.in_bounds(r, c) and merged.data[r, c] == UNKNOWN
    r, c = merged.world_to_cell(far_victim[0] + 1.9, far_victim[1] - 1.9)
    assert merged.in_bounds(r, c)


def test_frontier_goals_keep_nav2_footprint_clearance():
    """Regression: goals must not sit inside Nav2's inscribed radius (0.22 m)."""
    truth = make_house(0.05)
    g = truth.copy()
    c0 = g.world_to_cell(0.0, 0.0)[1]
    g.data[:, c0:] = UNKNOWN  # east half unexplored
    occ_y, occ_x = np.nonzero(g.occupied_mask())
    ox, oy = g.cell_to_world(occ_y, occ_x)
    for pose in (Pose2D(-2.5, 3.5), Pose2D(-2.0, -0.5)):
        for c in FrontierPlanner().evaluate(g, pose):
            assert np.min(np.hypot(ox - c.x, oy - c.y)) >= 0.22, (c.x, c.y)



# ------------------------------------------------------ victim geometry
from multi_rescue.core.victim_geometry import (  # noqa: E402
    CameraModel,
    fuse_ranges,
    ground_range,
    ground_range_sigma,
    height_range,
    observation_cov,
    person_pixel_rows,
)

WAFFLE_CAM = CameraModel.from_fov(960, 540, 1.02974)
CAM_H = 0.116


def test_ground_range_is_very_sensitive_at_distance():
    # one pixel at 4 m from a 12 cm high camera is ~0.16 m of range
    per_px = ground_range_sigma(4.0, CAM_H, WAFFLE_CAM.fy, 1.0, 0.0)
    assert 0.12 < per_px < 0.2
    # this is what produced the 1.74 m error in the first Gazebo run
    assert ground_range_sigma(4.0, CAM_H, WAFFLE_CAM.fy, 10.0, 0.0) > 1.4
    assert ground_range_sigma(1.5, CAM_H, WAFFLE_CAM.fy, 5.0, 0.005) < 0.2


def test_range_cues_recover_distance_and_respect_clipping():
    for d in (1.5, 3.0, 6.0, 8.0):
        top, bottom = person_pixel_rows(d, CAM_H, 1.75, WAFFLE_CAM)
        g = ground_range(bottom, WAFFLE_CAM, CAM_H)
        assert g is not None and abs(g.d - d) < 1e-6
        h = height_range(top, bottom, WAFFLE_CAM, 1.75)
        if d < 5.0:
            assert h is None  # head above the image: no height cue up close
        else:
            assert h is not None and abs(h.d - d) < 1e-6 and h.sigma < 0.2 * d
            assert h.sigma < g.sigma  # at long range the height cue is better
    f = fuse_ranges(ground_range(person_pixel_rows(7.0, CAM_H, 1.75, WAFFLE_CAM)[1], WAFFLE_CAM, CAM_H),
                    height_range(*person_pixel_rows(7.0, CAM_H, 1.75, WAFFLE_CAM), WAFFLE_CAM, 1.75))
    assert f.method == "ground+height" and abs(f.d - 7.0) < 1e-6


def test_two_views_triangulate_despite_bad_ranges():
    """Each view puts the victim 1.5 m too far along its line of sight (the
    real failure mode); fused, the bearings intersect at the truth."""
    truth = np.array([6.1, -4.4])
    est = VictimEstimator()
    for src, cam in (("tb3_0", (6.1, 0.0)), ("tb3_1", (1.5, -4.4))):
        u = (truth - cam) / np.linalg.norm(truth - cam)
        meas = truth + 1.5 * u
        d = float(np.linalg.norm(meas - cam))
        cov = observation_cov(cam, meas, sigma_r=1.2, sigma_b=0.02)
        o = Observation(meas[0], meas[1], d, 0.0, src, cov=cov, viewpoint=cam)
        assert (est.add(o) if src == "tb3_0" else est.set_external(o))
    x, y = est.estimate
    assert math.hypot(x - truth[0], y - truth[1]) < 0.3
    assert est.sigma_max < 0.3


def test_repeated_frames_from_one_spot_are_not_overcounted():
    est = VictimEstimator()
    cam = (6.1, 0.0)
    cov = observation_cov(cam, (6.1, -5.9), sigma_r=1.0, sigma_b=0.02)
    for k in range(50):
        est.add(Observation(6.1, -5.9, 5.9, float(k), "tb3_0", cov=cov, viewpoint=cam))
    # still ~1 m uncertain along the line of sight, not 1/sqrt(50) of it
    assert est.sigma_max > 0.9
    # a detection 1.4 m nearer along the same line is consistent, not an outlier
    assert est.matches(6.1, -4.5, cov=observation_cov(cam, (6.1, -4.5), 0.4, 0.02))
    assert not est.matches(3.0, -5.9, cov=observation_cov(cam, (3.0, -5.9), 0.4, 0.02))


def test_keepout_marks_disc_occupied():
    from multi_rescue.core.grid import OCCUPIED
    from multi_rescue.core.merge import apply_keepout

    g = GridMap(np.zeros((200, 200), dtype=np.int8), 0.05, 0.0, 0.0, "map")
    apply_keepout(g, [(5.0, 5.0, 0.6)])
    assert g.data[g.world_to_cell(5.0, 5.0)] == OCCUPIED
    assert g.data[g.world_to_cell(5.7, 5.0)] == 0
    assert abs(float((g.data == OCCUPIED).sum()) * 0.0025 - math.pi * 0.36) < 0.05
