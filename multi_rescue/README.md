# multi_rescue: two TurtleBots, behaviour trees, one victim

Two TurtleBot3 Waffles explore the house world together. Each robot runs a
**py_trees_ros behaviour tree** that explores, detects the victim with the
midterm YOLOX detector, **calls the other robot** to the victim's location and
waits for its teammate's camera to **confirm** the victim. The mission succeeds
when **both robots are within 2 m of the victim**, with a 5-minute timeout.

It builds on the midterm project:
* `midterm/` stays as it was. Its `HumanDetector` (YOLOX, NMS, ground-plane
  projection) is subclassed, not copied.
* The Nav2 parameters (RPP at 0.5 m/s, tolerances, inflation) and the
  slam_toolbox parameters are the midterm's validated files, namespaced per
  robot.
* The world is the midterm house with the human at (6.1, −4.4).
* Each robot also publishes the midterm `project_status/Status` message on
  `/<robot>/status`.

It also builds on Assignment 4 (BT Lab "Operation Quick Rescue"). The same
behaviour-tree patterns now run on real robots with py_trees_ros:
topic-only communication, debounced `/victim_found` calls, Cooldown, Timeout
with a "Set True" fallback, Force Success around publishes, Mem.Sequence and
priority selectors. See §2.1 for the node-by-node mapping.

---

## 1. What runs

```mermaid
flowchart LR
  subgraph tb3_0 [namespace /tb3_0]
    G0[Gazebo plugins<br/>scan, odom, camera] --> S0[slam_toolbox] --> M0[/tb3_0/map/]
    G0 --> D0[victim_detector<br/>midterm YOLOX] --> BT0[rescue_bt<br/>py_trees_ros]
    BT0 <--> N0[Nav2]
  end
  subgraph tb3_1 [namespace /tb3_1]
    G1[Gazebo plugins] --> S1[slam_toolbox] --> M1[/tb3_1/map/]
    G1 --> D1[victim_detector] --> BT1[rescue_bt]
    BT1 <--> N1[Nav2]
  end
  M0 & M1 --> MM[map_merger] --> MAP[/map + /camera_coverage/]
  MAP --> BT0 & BT1 & N0 & N1
  BT0 <-->|/victim_found<br/>/victim_confirmed<br/>/team/robot_state| BT1
  BT0 & BT1 --> MON[mission_monitor] -->|/mission/status| BT0 & BT1
```

| Node | Per robot? | Role |
|---|---|---|
| `spawn_entity` + `robot_state_publisher` | yes | Waffle with every frame prefixed (`tb3_0/base_footprint`, …) |
| `slam_toolbox` | yes | Map in the robot's own frame `<r>/map` |
| Nav2 (controller, planner, behaviors, bt_navigator, velocity smoother) | yes | `navigate_to_pose` and `spin` on the **merged** map |
| `victim_detector` | yes | Midterm YOLOX detector plus namespaced frames and a continuous `detections` stream |
| `rescue_bt` | yes | The behaviour tree (py_trees_ros), see §2 |
| `map_merger` | team | Frame alignment, `/map` merge, camera-coverage layer, removal of teammate "ghosts" |
| `mission_monitor` | team | Starts the clock, checks 2 m / 300 s against Gazebo ground truth, writes results |

### One map frame for both robots (TF)

There is one global `/tf` tree, and every robot frame carries the robot's name:

```
map ─┬─ tb3_0/map ── tb3_0/odom ── tb3_0/base_footprint ── tb3_0/base_link ── tb3_0/camera_rgb_optical_frame ...
     │   (static)     (slam_toolbox)  (gazebo diff drive)     (robot_state_publisher, frame_prefix)
     └─ tb3_1/map ── tb3_1/odom ── tb3_1/base_footprint ── ...
```

* The launch file rewrites the Waffle SDF so the Gazebo plugins publish
  prefixed frames (`launch_utils.render_robot_sdf`). `spawn_entity
  -robot_namespace` namespaces the topics.
* `map_merger` publishes the static `map → <r>/map` once per robot, while
  the robot is still at its spawn pose. The transform is
  `spawn_pose ∘ (odom→base)⁻¹`, which is correct for both Gazebo odometry
  conventions: world-referenced odometry (gazebo_ros_diff_drive's default)
  gives identity, and encoder odometry gives the spawn pose.
* After that, Nav2, both BTs, both detectors and the monitor all work in
  `map`. A victim location is meaningful to both robots without any
  conversion.

### Map merging

`map_merger` crops each slam_toolbox map to its known cells and resamples it
into a growing global canvas. The fusion rule is: unknown loses; occupied
beats free (never plan through a wall).

Two additions came out of testing:
1. **Margin around robots and the victim.** The canvas always extends 7 m
   around each robot and the reported victim. The camera sees people beyond
   LiDAR range, and Nav2 rejects goals that lie outside its costmap.
2. **Swept-area clearing.** Each robot's LiDAR sees its teammate, so a SLAM
   map can keep an obstacle where the teammate once stood. Any cell a robot
   body has driven through is forced free in the merged map.

Both Nav2 global costmaps use the merged `/map` as their static layer. A
robot called to the victim can therefore plan through rooms only its
teammate has mapped.

---

## 2. The behaviour tree (same tree on both robots)

Both robots run the same tree. Which of the two robot behaviours a robot
takes, **Finder** or **Responder**, emerges from who sees the victim first.

```
Rescue[tb3_0]                                   Parallel (SuccessOnAll, unsynchronised)
├── Sense                                       Sequence: Read Topic -> blackboard, every tick
│   ├── Mission2BB  Map2BB  Pose2BB  Team2BB
│   ├── Victim2BB          detections + /victim_found + /victim_confirmed -> fused estimate
│   └── Ready?
├── Decide                                      Selector, no memory (re-evaluated every tick)
│   ├── Mission Over       ->[MissionOver?, Halt (cancel goals)]
│   ├── Await Start        ->[Inverter(MissionRunning?), Idle(WAITING)]
│   ├── Unstick            FAILURE unless wedged (< 0.4 m in 35 s): raw reverse/turn/creep, ban that goal
│   ├── Respond To Victim  ->[VictimKnown?, Role, ReportConfirmation, UpdateApproachSlot, Reach, Confirm, Hold]
│   │   ├── Role           ?( Finder    ->[FoundByMe?, ForceSuccess(->[SeenConsistently?, CallNeeded?, Cooldown?, Publish /victim_found])]
│   │   │                   | Responder ->[CalledByTeammate?, AnswerCall]
│   │   │                   | NoRoleYet )
│   │   ├── ForceSuccess(->[WasCalled?, Confirmed?, NotReported?, Publish /victim_confirmed])
│   │   ├── Reach Victim   ?( AtVictim? | NavigateToSlot | ReplanApproach )
│   │   ├── Confirm        ?( Confirmed? | Attempted? | Timeout(8 s, Mem->[FaceVictim, AwaitOwnDetection]) | SetTrue(confirm_attempted) )
│   │   └── HoldAtVictim
│   └── Explore
│       ├── BootstrapMap   turn in place while the map has < 8 m² free (SLAM needs motion)
│       ├── Sweep Once     ?( SweepDone? | InitialSweep )                      (off by default)
│       └── Search         ?( Mem->[SelectFrontier, ?(GoToFrontier | Skip), LookAroundIfVisual] | Idle(NO_TARGETS) )
└── ReportState                                 /team/robot_state at 2 Hz
```

`->` is a Sequence and `?` is a Selector. Leaves are in `bt/behaviours.py` and
the structure is in `bt/tree.py`.

The tree structure handles priorities:

* **Preemption.** `Decide` has no memory. When a victim becomes known (from
  this robot's camera or a teammate's call), *Respond To Victim* takes over on
  the next tick. The selector then invalidates the running `GoToFrontier`,
  which cancels its Nav2 goal, unless the response branch already sent a
  newer goal that preempts it inside Nav2.
* **Conditions with hysteresis.** `AtVictim?` latches at 1.2 m and releases at
  1.6 m. Reaching 1.2 m therefore *ends* the approach early: the navigation
  leaf is invalidated and the robot stops, with no need to reach the exact
  slot. The release radius leaves about 0.4 m of margin for estimate error
  against the 2 m criterion.
* **Recovery by fallback.** A failed approach goes to `ReplanApproach`, which
  blacklists that slot and picks another on the next tick. A failed frontier
  is banned for 30 s, doubling each time the same spot fails again (cap
  240 s), and the "Skip" leaf moves on. Short first bans matter in Gazebo: a
  doorway that fails once during a slow Nav2 recovery is retried soon.
* **Watchdogs.** `Unstick` drives a wedged robot out with raw velocity
  commands (Nav2 refuses to move a robot that sits inside an inflated
  obstacle). `BootstrapMap` turns the robot in place when SLAM's first map is
  almost empty, because slam_toolbox only adds scans after motion.
* **Smooth handover.** `GoToFrontier` returns SUCCESS early when its target
  has been explored by either robot or a clearly better target appears. It
  leaves the Nav2 goal running, so the next goal preempts it and the robot
  doesn't stop between targets (there is a test for this).

Watch the live tree with `py-trees-tree-viewer`, or pass `print_tree:=true`.

### 2.1 How this maps onto Assignment 4

| Assignment 4 (BT Playground) | Here (py_trees_ros) | Notes |
|---|---|---|
| R1 Scout `Parallel(Navigate To ‖ Selector(Victim Near? …))` | `Rescue` root `Parallel(Sense ‖ Decide ‖ ReportState)` | Sensing runs every tick alongside whatever `Decide` is doing, so a detection during any navigation is noticed immediately |
| R1 `Victim Near? → Wait 2 → Force Succ.(Publish /victim_found)` | Finder: `FoundByMe? → ForceSuccess(SeenConsistently? → CallNeeded? → Cooldown? → Publish /victim_found)` | Debounce on evidence (≥ 2 own detections on top of the detector's 3 frames) instead of ticks. A4's report found that a shorter wait caused trouble |
| R3 `Cooldown(5)` around publishes | `Cooldown?` condition (1 s), plus `CallNeeded?` | Re-sends only until teammates acknowledge, or when the estimate moves |
| R2 Medic `Read Topic /victim_found → Check BB` | `Victim2BB` (Read Topic) → Responder `CalledByTeammate? → AnswerCall` | Each robot has its own local blackboard (`/<robot>/…`); no shared blackboard, as in A4 |
| R2 `Timeout(14, Rescue Victim)` → `Set True v2_done` | `Timeout(8 s, Mem→[FaceVictim, AwaitOwnDetection])` → `SetTrue(confirm_attempted)` | Timeout uses the robot's (simulation) clock; py_trees' own Timeout would use wall time |
| R2 `Inverter(Check BB v2_done)` guards | `Confirmed?` / `Attempted?` / `NotReported?` flags, `Inverter(MissionRunning?)` | Latched blackboard flags stop finished work from re-running |
| R1 `Mem.Sequence` over route legs (Q2 of the report) | `Mem→[SelectFrontier, GoToFrontier, LookAround]`, `Mem→[FaceVictim, AwaitOwnDetection]` | Same reason: continue the current step instead of restarting every tick. The fixed route is replaced by frontier exploration |
| R2 `Utility Sel.` between delivery routes | Utility-scored frontier choice inside `SelectFrontier` (§2.2) | Scores many generated candidates instead of a few hand-built branches |
| `Topic Has? (/corridor_blocked, max age 8)` | Teammate state ignored after 5 s (`TEAM_STALE_S`) | Topic freshness |
| R2 rescue range 18 → 25 (report Q4: stalled just outside range) | Arrive 1.2 m / release 1.6 m against the 2 m criterion | Same lesson: margin between "stop" and "counts as success" |
| — (new) | `/victim_confirmed` reply, `ReplanApproach` recovery, `Halt` on mission over | Closes the call/answer loop, which A4 left one-way |

Topic names follow A4 (`/victim_found`). `/victim_confirmed` is the
responder's answer. `/team/robot_state` (pose, mode, goal, victim_known)
carries the acknowledgement and the exploration coordination.

### 2.2 Exploration: coordinated frontiers plus camera coverage

Each robot scores frontier clusters on the merged map (`core/frontiers.py`):

```
U(f) = w_gain·unknown_area(f) + w_visual·unseen_by_camera(f) − w_dist·path_length(f) − w_turn·|Δheading|
       − w_coord·max(0, 1 − |f − teammate_goal| / 3 m)  − w_voronoi·[teammate is closer to f]
```

* `path_length` is a geodesic distance on a 0.1 m grid (SciPy Dijkstra, with a
  numpy fallback), so a frontier behind a wall doesn't look close. Goals snap
  to reachable, inflation-free cells, so Nav2 accepts them.
* **Coordination is decentralised.** Each robot broadcasts its pose and current
  goal. The teammate-goal and Voronoi terms split the house without a central
  allocator.
* **Camera coverage.** LiDAR can map a room through a doorway while the
  narrow camera (59°) never looks in. `map_merger` ray-casts both cameras'
  frustums and publishes `/camera_coverage`. Unseen free space adds gain.
  Once LiDAR frontiers run out, unseen regions become "visual" targets: the
  robot drives there and turns on the spot.

### Calling the teammate and confirming

1. A detector publishes `detections` after 3 consecutive frames, with a
   ground-plane projection of the feet in `map`.
2. **Finder.** Once it has two accepted detections (the debounce), it
   publishes `/victim_found` (latched). It re-sends at most once per second
   (Cooldown) until every teammate's `RobotState.victim_known` is true (the
   acknowledgement), and again whenever its estimate improves.
3. **Responder.** It reads `/victim_found`, answers (its state now shows
   `victim_known`), and drives over. As soon as its own camera re-detects the
   victim, it publishes `/victim_confirmed` with its own observation. This
   happens *during* the approach, not only after arriving (a test covers
   this ordering).
4. Both robots fuse observations with weights 1/range², because close
   detections are more accurate. Teammate reports *replace* older ones rather
   than accumulate, and each robot broadcasts only its own-camera estimate
   (no echo).
5. `UpdateApproachSlot` picks a spot on 0.9 / 1.1 / 1.3 m rings with line of
   sight to the victim and 0.3 m clearance. Slots stay ≥ 0.9 m apart; the
   higher robot id yields, and a robot already standing there never yields.
6. **Confirmation** is defined as the teammate's own camera independently
   detecting a person within 1 m of the reported location, from up to 6 m.
   The Waffle camera is about 0.1 m above the floor and sees mostly legs up
   close, so detections during the approach count. On arrival without a
   detection, the robot turns to face the victim and looks, bounded by
   the 8 s Timeout; then it sets `confirm_attempted` and holds position anyway (the 2 m criterion is what is scored).

---

## 3. Build and run (Ubuntu 22.04, ROS 2 Humble, Gazebo Classic 11)

```bash
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-turtlebot3-gazebo ros-humble-turtlebot3-description \
     ros-humble-slam-toolbox ros-humble-navigation2 ros-humble-py-trees ros-humble-py-trees-ros \
     ros-humble-py-trees-ros-interfaces python3-scipy python3-opencv
# optional live tree viewer (if packaged for your distro): ros-humble-py-trees-ros-viewer

mkdir -p ~/rescue_ws/src && cd ~/rescue_ws/src
# copy/clone this repository here (folders midterm/, project_status/, rescue_interfaces/, multi_rescue/)
cd ~/rescue_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash

ros2 launch multi_rescue multi_rescue.launch.py rviz:=true   # or: src/<repo>/run_multi.sh
```

`midterm`'s package.xml still declares `frontier_exploration_ros2` (no longer
used here). If that package isn't in your workspace, add
`--skip-keys frontier_exploration_ros2` to the `rosdep install` line; colcon
builds fine without it. `multi_rescue` only uses `midterm` for the detector
class and the ONNX model.

Useful launch arguments:

| Argument | Default | |
|---|---|---|
| `gui` / `rviz` | `true` / `false` | Gazebo client / RViz layout (`rviz/multi_rescue.rviz`) |
| `robots` | `tb3_0:-2.5,3.5,0.0;tb3_1:-2.0,1.0,0.0` | names and spawn poses (world frame) |
| `timeout` | `300.0` | mission timeout (s, sim time) |
| `print_tree` | `false` | dump each BT with statuses every ~5 s |
| `show_camera` | `false` | OpenCV windows with detections (midterm `show`) |
| `camera_width/height/rate` | `960/540/15` | lighter Gazebo cameras (YOLOX letterboxes to 640 anyway; FOV unchanged). `0` keeps the model's 1920×1080 @ 30 |
| `victim_x/y` | `6.1/-4.4` | ground truth for **scoring only**; robots never see it |

Tuning lives in `config/rescue.yaml` (BT, merger, monitor), `config/nav2_multi.yaml`
and `config/slam_multi.yaml`. Every BT field in `bt/config.py` is a ROS
parameter of `rescue_bt` (`explore.w_coord`, `victim.arrive_radius`, …).

### What a run looks like

1. **Startup.** Spawn, SLAM and Nav2 come up. `map_merger` logs
   `aligned tb3_0: map -> tb3_0/map = (...)`. Each BT shows `WAITING` until
   it has a map, a pose and an active Nav2.
2. **Start.** `mission_monitor` logs `all robots ready -> mission STARTED`.
   The clock starts here, so setup time isn't counted.
3. **Search.** Both robots explore different parts of the house. RViz shows
   the frontier candidates and targets on `/<r>/explore/markers`.
4. **Call.** `[tb3_x] calling teammates ['tb3_y'] to victim at (...)`, then
   `[tb3_y] answering call from tb3_x` and the second robot turns around.
5. **Confirm.** `[tb3_y] victim CONFIRMED: my camera independently detected
   it ...` and `published /victim_confirmed`. `mission_monitor` logs
   `tb3_y confirmed the victim`.
6. **Finish.** `mission_monitor` prints a summary (time to find, time to
   success, final distances, estimate error) and writes
   `~/.ros/multi_rescue_results/mission_<date>.json`.

Times are **simulation time**. With two robots, YOLOX and Gazebo on one PC
the real-time factor may drop below 1; the JSON also records wall-clock time.

---

## 4. Testing without Gazebo

`core/` and `bt/` don't import ROS. `sim/kinematic_sim.py` drives the
**identical behaviour tree** through a 2-D simulation that implements the
same `RobotIO` interface as the ROS adapter. It simulates:
* LiDAR and per-robot maps in *different* frames (so alignment and merging
  are exercised)
* a 59° camera with range-dependent noise and the 3-frame rule
* Nav2-like navigation through unknown space, `spin`, team topics with
  latency, and the mission judge

The synthetic floor plan is house-*like* (rooms, doors, furniture), not the
Gazebo house.

```bash
python3 -m pytest src/<repo>/multi_rescue/test        # 44 tests: core, launch helpers, BT end-to-end
ros2 run multi_rescue offline_sim --plot run.png     # one mission, JSON summary + trajectory plot
ros2 run multi_rescue offline_sim --runs 10
```

![offline run](docs/offline_sim_assignment_scenario.png)

*Assignment spawns and victim position in the synthetic house: tb3_1 finds
the victim at 48 s and calls tb3_0 on `/victim_found`. tb3_0's own camera
confirms it at 58 s (`/victim_confirmed`), and both are within 2 m at 60 s.*

Results from the offline simulator (not Gazebo):

| Scenario set | Result |
|---|---|
| 6 victim positions × 3 spawn layouts (final version) | **18/18 succeeded**, mean 42 s, worst 66 s (limit 300 s) |
| 5 victim positions × 2 seeds with 3× detection noise, 1 s comms latency, 30 % dropped team messages (final version) | 7/10 succeeded; in the 3 failures one robot ended 2.0–2.35 m from the victim |
| Ablation (12 scenarios, earlier version): coordination terms (`w_coord`, `w_voronoi`) off | **3/12 timed out**, mean 99 s (vs 12/12 and 45 s) |
| Ablation (earlier version): initial 360° sweep on | Mixed: mean 41 s vs 45 s and worst case 90 s vs 118 s, but the assignment-like scenario takes 77 s vs 60 s |

The initial sweep stays **off** by default. It only helps when the victim is
visible from a spawn point. In the real assignment the victim at (6.1, −4.4)
is far from both spawns, so the spin would just cost about 7 s. Turn it on
with `initial_sweep: true` in `config/rescue.yaml` for unknown victim
placements.

The sim found real bugs that the unit tests didn't:
* a livelock where the robot stood on a slot that had drifted out of range of
  the refined victim estimate
* frontier goals inside wall inflation (planner inflation is now 0.25 m, at
  least Nav2's 0.22 m footprint radius)
* victim reports landing outside the map
* approach slots placed in unmapped space behind a wall

All four are fixed; the first three have regression tests. The Assignment 4
refactor found one more: `/victim_confirmed` was first placed after "Reach
Victim", so it only went out after arrival. It now fires as soon as the
camera confirms. The simulated
navigator has a simple "back out" recovery standing in for Nav2's
backup/spin recoveries.

---

## 5. What has and hasn't been verified

Verified (sandbox without ROS):
* all `core/` algorithms (unit tests)
* the full BT logic end to end with the real tree code (offline sim)
* the launch helpers (SDF rewriting, Nav2/SLAM parameter rendering) against
  the Waffle SDF structure
* lint
* control-flow smoke tests of the ROS nodes against stubbed rclpy and
  message types, including loading the midterm YOLOX model with `cv2.dnn`
  and checking the ground-projection maths

**Gazebo results (WSL, one PC, real-time factor ≈ 0.75–0.8).** Runs during
development, each with the default spawns and the victim at (6.1, −4.4):

| Version | Runs | Succeeded | Time to find / time to success (successful runs, sim s) |
|---|---|---|---|
| v8 | 1 | 1 | 122.6 / 158.8 |
| v11 | 4 | 3 | 89.1 / 141.1, 110.3 / 149.8, 120.6 / 159.2 |
| v12 | 3 | 0 | – |
| v13 | 3 | 1 | 134.7 / 179.9 |

Successful runs follow the intended sequence: one robot's camera finds the
victim, it publishes `/victim_found` within a second, the teammate answers,
drives over and its own camera confirms on `/victim_confirmed`.

Failure modes seen in Gazebo and what was done about them:
1. **A robot physically pinned in the north-east room** around (5.4–5.7, 4.6).
   This caused every tb3_1 failure from run 10 on. Its position did not
   change even under raw velocity commands, so no software escape frees it,
   and the mission cannot succeed because both robots must reach the victim.
   Likely cause: furniture that the 2-D LiDAR plane does not fully see. An
   optional `keepout` parameter of `map_merger` can mark such spots as
   obstacles; it is **off** by default. Future work: a depth sensor in the
   obstacle layer, or relaxing the "both robots" requirement when one is
   disabled.
2. **Robots never moving at the start** (SLAM's first scan nearly empty and no
   new scans without motion): fixed by `BootstrapMap`.
3. **The only doorway to the east half banned for the whole mission** after one
   slow recovery: fixed by short, escalating bans and a 20 s progress timeout.
4. **"Extrapolation into the future" TF errors** aborting Nav2 goals: reduced
   with slam_toolbox `transform_timeout: 0.5` and `scan_queue_size: 5`.
5. **Robot stuck elsewhere** (e.g. (−0.62, 0.07), (−3.39, 3.30)): `Unstick`
   freed it.

Every run writes `~/.ros/multi_rescue_results/mission_<date>.json`. To run
several missions in a row (the launch shuts down by itself 5 s after the
result; `exit_on_finish:=false` keeps it running):

```bash
for i in 1 2 3; do
  ros2 launch multi_rescue multi_rescue.launch.py rviz:=true > run_$i.log 2>&1
  pkill -f gzserver; pkill -f gzclient; pkill -f rviz2; sleep 5
done
```

**Field notes from WSL:**
* `rescue_bt` crashed on its first warning: rclpy forbids logging from one
  call site with different severities. Fixed.
* `rescue_bt` and `victim_detector` respawn: a restarted tree picks the
  mission and victim reports back up from the latched topics.
* Under heavy CPU load, transform tolerances are 0.5 s, the controller runs at
  10 Hz, YOLOX at 2 Hz per robot and the cameras at 10 Hz.
* Gazebo's online model lookup is switched off, so start-up doesn't stall.
* `gui:=false` saves CPU. If RViz does not open, `export LIBGL_ALWAYS_SOFTWARE=1`.
* Every 10 s `map_merger` logs how many SLAM maps it has from each robot and
  each `victim_detector` logs frames, person detections and published
  detections, which makes a failed run easy to diagnose from the log.

Quick health checks:

```bash
ros2 run tf2_tools view_frames                      # map -> tb3_0/map -> tb3_0/odom -> tb3_0/base_footprint ...
ros2 topic echo /team/robot_state --field mode      # WAITING -> EXPLORING -> APPROACHING_VICTIM -> AT_VICTIM
ros2 topic echo /mission/status
```

---

## 6. Layout

```
multi_rescue/
  multi_rescue/core/      grid, merge, frontiers, coverage, approach, victim, mission   (no ROS)
  multi_rescue/bt/        interfaces (RobotIO), config, behaviours, tree                (no ROS)
  multi_rescue/ros/       ros_io, rescue_bt_node, map_merger_node, mission_monitor_node, victim_detector
  multi_rescue/sim/       house (synthetic floor plan), kinematic_sim (offline harness)
  multi_rescue/launch_utils.py
  launch/multi_rescue.launch.py   config/*.yaml   worlds/   rviz/   test/   docs/
rescue_interfaces/        RobotState, VictimReport, VictimDetection, MissionStatus
```
