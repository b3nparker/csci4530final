"""Behaviour tree for one robot of the search team. Both robots run the same
tree; which of the two robot behaviours (Finder or Responder) a robot takes
emerges from who sees the victim first.

    Rescue[<id>]                                  Parallel (SuccessOnAll, unsynchronised)
    ├── Sense                                     Sequence: Read Topic -> blackboard, every tick
    │   ├── Mission2BB, Map2BB, Pose2BB, Team2BB
    │   ├── Victim2BB          detections, /victim_found, /victim_confirmed -> fused estimate
    │   └── Ready?
    ├── Decide                                    Selector (no memory -> re-evaluated each tick)
    │   ├── Mission Over       ->[MissionOver?, Halt]
    │   ├── Await Start        ->[Inverter(MissionRunning?), Idle(WAITING)]
    │   ├── Respond To Victim  ->[VictimKnown?, Role, ReportConfirmation, Localise, UpdateApproachSlot, Reach, Confirm, Hold]
    │   │   ├── Role           ?( Finder    ->[FoundByMe?, ForceSuccess(->[SeenConsistently?, CallNeeded?, Cooldown?, Publish /victim_found])]
    │   │   │                   | Responder ->[CalledByTeammate?, AnswerCall]
    │   │   │                   | NoRoleYet )
    │   │   ├── ForceSuccess(->[WasCalled?, Confirmed?, NotReported?, Publish /victim_confirmed])
    │   │   ├── Localise       ?( EstimateGood? | BudgetSpent? | Mem->[ChooseViewpoint, NavigateToViewpoint, FaceVictim,
    │   │   │                                                          Timeout(4 s, AwaitFreshDetection)] | ObservationFailed )
    │   │   ├── Reach Victim   ?( AtVictim? | NavigateToSlot | ReplanApproach )
    │   │   ├── Confirm        ?( Confirmed? | Attempted? | Timeout(8 s, Mem->[FaceVictim, AwaitOwnDetection]) | SetTrue(confirm_attempted) )
    │   │   └── HoldAtVictim
    │   └── Explore
    │       ├── Sweep Once     ?( SweepDone? | InitialSweep )
    │       └── Search         ?( Mem->[SelectFrontier, ?(GoToFrontier | Skip), LookAroundIfVisual] | Idle(NO_TARGETS) )
    └── ReportState                               /team/robot_state at 2 Hz

Because ``Decide`` has no memory, a victim detection (own or a teammate's
call) switches the robot from exploring to responding on the very next tick:
the selector invalidates the running GoToFrontier, which cancels its Nav2
goal unless the response branch already sent a newer one.
"""

from __future__ import annotations

import py_trees
from py_trees.common import Status
from py_trees.composites import Parallel, Selector, Sequence
from py_trees.decorators import FailureIsSuccess, Inverter

from . import behaviours as b
from .config import RescueConfig
from .interfaces import RobotIO


def create_tree(cfg: RescueConfig, io: RobotIO) -> tuple[py_trees.behaviour.Behaviour, b.Context]:
    b.init_blackboard(cfg)
    ctx = b.Context(cfg, io)

    sense = Sequence(
        name="Sense",
        memory=False,
        children=[
            b.Mission2BB("Mission2BB", ctx),
            b.Map2BB("Map2BB", ctx),
            b.Pose2BB("Pose2BB", ctx),
            b.Team2BB("Team2BB", ctx),
            b.Victim2BB("Victim2BB", ctx),
            b.ReadyCheck("Ready?", ctx),
        ],
    )

    mission_over = Sequence(
        name="Mission Over",
        memory=False,
        children=[b.MissionOver("MissionOver?", ctx), b.Halt("Halt", ctx)],
    )

    await_start = Sequence(
        name="Await Start",
        memory=False,
        children=[
            Inverter(name="Not Started?", child=b.MissionRunning("MissionRunning?", ctx)),
            b.Idle("Wait", ctx, mode="WAITING"),
        ],
    )

    # ---- the two robot behaviours once a victim is known --------------
    # Finder:    Victim seen (debounced) -> Force Success( call: Cooldown -> Publish /victim_found )
    # Responder: Read Topic /victim_found -> answer (ack = victim_known in our RobotState)
    call = Sequence(
        name="Call Teammate",
        memory=False,
        children=[
            b.SeenConsistently("SeenConsistently?", ctx),
            b.CallNeeded("CallNeeded?", ctx),
            b.CooldownElapsed("Cooldown?", ctx),
            b.PublishVictimFound("Publish /victim_found", ctx),
        ],
    )
    finder = Sequence(
        name="Finder",
        memory=False,
        children=[b.FoundByMe("FoundByMe?", ctx), FailureIsSuccess(name="Force Success", child=call)],
    )
    responder = Sequence(
        name="Responder",
        memory=False,
        children=[b.CalledByTeammate("CalledByTeammate?", ctx), b.AnswerCall("AnswerCall", ctx)],
    )
    role = Selector(name="Role", memory=False, children=[finder, responder, b.AlwaysSucceed(name="No Role Yet")])

    # Localise Victim: a low camera gives poor range at a distance and sees
    # only legs up close, so look from ~3 m (and from a second angle) until
    # the fused estimate is tight, then close in.
    observe = Sequence(
        name="Observe",
        memory=True,
        children=[
            b.ChooseViewpoint("ChooseViewpoint", ctx),
            b.NavigateToViewpoint("NavigateToViewpoint", ctx),
            b.FaceVictim("FaceVictim (observe)", ctx),
            b.ClockTimeout(
                f"Timeout {cfg.victim.observe_timeout:.0f}s",
                b.AwaitFreshDetection("AwaitFreshDetection", ctx),
                cfg.victim.observe_timeout,
                io.now,
            ),
        ],
    )
    localise = Selector(
        name="Localise Victim",
        memory=False,
        children=[
            b.EstimateGood("EstimateGood?", ctx),
            b.ObserveBudgetSpent("ObserveBudgetSpent?", ctx),
            observe,
            b.AlwaysSucceed(name="Observation Failed"),
        ],
    )

    reach = Selector(
        name="Reach Victim",
        memory=False,
        children=[
            b.AtVictim("AtVictim?", ctx),
            b.NavigateToSlot("NavigateToSlot", ctx),
            b.ReplanApproach("ReplanApproach", ctx),
        ],
    )
    look = Sequence(
        name="Look For Victim",
        memory=True,
        children=[b.FaceVictim("FaceVictim", ctx), b.AwaitOwnDetection("AwaitOwnDetection", ctx)],
    )
    confirm = Selector(
        name="Confirm",
        memory=False,
        children=[
            b.VictimConfirmed("Confirmed?", ctx),
            b.ConfirmAttempted("Attempted?", ctx),
            b.ClockTimeout(f"Timeout {cfg.victim.confirm_timeout:.0f}s", look, cfg.victim.confirm_timeout, io.now),
            b.SetFlag(
                "Set True: confirm_attempted", ctx, "confirm_attempted", True,
                log="could not confirm visually; holding position next to the reported victim", level="warn",
            ),
        ],
    )
    report_confirmation = FailureIsSuccess(
        name="Force Success",
        child=Sequence(
            name="Report Confirmation",
            memory=False,
            children=[
                b.WasCalled("WasCalled?", ctx),
                b.VictimConfirmed("Confirmed?", ctx),
                b.NotReported("NotReported?", ctx),
                b.PublishVictimConfirmed("Publish /victim_confirmed", ctx),
            ],
        ),
    )
    respond = Sequence(
        name="Respond To Victim",
        memory=False,
        children=[
            b.VictimKnown("VictimKnown?", ctx),
            role,
            report_confirmation,  # never blocks; fires the moment our camera confirms
            localise,
            b.UpdateApproachSlot("UpdateApproachSlot", ctx),
            reach,
            confirm,
            b.HoldAtVictim("HoldAtVictim", ctx),
        ],
    )

    sweep_once = Selector(
        name="Sweep Once",
        memory=False,
        children=[b.SweepDone("SweepDone?", ctx), b.InitialSweep("InitialSweep", ctx)],
    )
    frontier_step = Sequence(
        name="Frontier Step",
        memory=True,
        children=[
            b.SelectFrontier("SelectFrontier", ctx),
            Selector(
                name="Go Or Skip",
                memory=False,
                children=[b.GoToFrontier("GoToFrontier", ctx), b.AlwaysSucceed(name="Skip")],
            ),
            b.LookAroundIfVisual("LookAroundIfVisual", ctx),
        ],
    )
    explore = Sequence(
        name="Explore",
        memory=False,
        children=[
            b.BootstrapMap("BootstrapMap", ctx),
            sweep_once,
            Selector(
                name="Search",
                memory=False,
                children=[frontier_step, b.Idle("Nothing Left", ctx, mode="NO_TARGETS")],
            ),
        ],
    )

    # Unstick: FAILURE (fall through) unless the robot has been wedged, then
    # it takes over until it has backed up and turned (any phase but holding)
    unstick = b.Unstick("Unstick", ctx, idle_status=Status.FAILURE)
    decide = Selector(name="Decide", memory=False, children=[mission_over, await_start, unstick, respond, explore])

    root = Parallel(
        name=f"Rescue[{cfg.robot_id}]",
        policy=py_trees.common.ParallelPolicy.SuccessOnAll(synchronise=False),
        children=[sense, decide, b.ReportState("ReportState", ctx)],
    )
    return root, ctx
