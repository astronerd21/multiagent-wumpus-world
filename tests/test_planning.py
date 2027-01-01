import ast
import itertools
import random
import unittest
from pathlib import Path

from src.communication.cnp import TaskType
from src.communication.message_bus import Message, MessageBus, MessageType
from src.environment.models import Action, AgentState, Direction
from src.planning import planner
from src.planning.planner import (
    AgentReport,
    SharedBeliefs,
    TeamPlanner,
    make_plan_abort_message,
    make_plan_done_message,
    make_plan_message,
    make_replan_request_message,
    plan_assignments,
)
from tests.helpers import make_world

EAST, NORTH, WEST = Direction.EAST, Direction.NORTH, Direction.WEST
EXPLORE, HUNT = TaskType.EXPLORE, TaskType.HUNT_WUMPUS


def row(length, y=0):
    return {(x, y) for x in range(length)}


def report(pos=(0, 0), direction=EAST, has_arrow=True, gold_count=0):
    return AgentReport(pos, direction, has_arrow, gold_count)


def tasks(plan):
    return {a: (p.task_type, p.target_cell) for a, p in plan.assignments.items()}


def brute_force(safe, frontiers, wumpuses, hp, agents):
    """Best (-assigned, cost, choices) over every combination of all tasks.

    Costs come from single-agent plans with exactly one open task.
    """
    capacities = {(EXPLORE, c): 1 for c in frontiers}
    capacities.update({(HUNT, w): hp for w in wumpuses})
    options = []
    for name, state in sorted(agents.items()):
        costs = [(None, 0)]
        for task_type, cell in capacities:
            beliefs = SharedBeliefs(
                safe=safe,
                explored=safe - {cell},
                # Other Wumpuses stay as targets because they block arrows.
                wumpus_targets={w: 1 for w in wumpuses} if task_type == HUNT else {},
            )
            blocked = [(name, HUNT, w) for w in wumpuses if w != cell]
            plan = plan_assignments(beliefs, {name: state}, 4, 4, blocked=blocked)
            if plan.assignments:
                costs.append(((task_type, cell), plan.total_cost))
        options.append([(name, task, cost) for task, cost in costs])

    scores = []
    for combination in itertools.product(*options):
        chosen = [(a, task, cost) for a, task, cost in combination if task]
        used = [task for _, task, _ in chosen]
        if all(used.count(task) <= capacities[task] for task in used):
            choices = tuple((a, task[1], task[0].value) for a, task, _ in chosen)
            total = sum(cost for _, _, cost in chosen)
            scores.append((-len(chosen), total, choices))
    return min(scores)


class AssignmentTests(unittest.TestCase):
    def test_minimizes_total_cost_instead_of_assigning_greedily(self):
        # Greedy by agent id gives a1 its nearest cell (0, 2) for 3 + 5 = 8.
        cells = {(x, y) for x in range(3) for y in range(3)}
        beliefs = SharedBeliefs(safe=cells, explored=cells - {(0, 0), (0, 2)})
        agents = {"a1": report((1, 1), NORTH), "a2": report((1, 2), NORTH)}
        plan = plan_assignments(beliefs, agents, 3, 3)
        self.assertEqual(
            tasks(plan), {"a1": (EXPLORE, (0, 0)), "a2": (EXPLORE, (0, 2))}
        )
        self.assertEqual(plan.total_cost, 4 + 2)

    def test_frontiers_are_not_shared(self):
        beliefs = SharedBeliefs(safe=row(3), explored={(0, 0), (1, 0)})
        plan = plan_assignments(beliefs, {"a2": report(), "a1": report()}, 3, 1)
        self.assertEqual(tasks(plan), {"a1": (EXPLORE, (2, 0))})
        self.assertEqual(plan.unassigned, ("a2",))

    def test_ties_go_to_the_lowest_agent_id_and_cell(self):
        beliefs = SharedBeliefs(safe={(1, 1), (0, 1), (2, 1)}, explored={(1, 1)})
        agents = {"b": report((1, 1), NORTH), "a": report((1, 1), NORTH)}
        plan = plan_assignments(beliefs, agents, 3, 3)
        self.assertEqual(tasks(plan), {"a": (EXPLORE, (0, 1)), "b": (EXPLORE, (2, 1))})

    def test_result_does_not_depend_on_input_order(self):
        cells = [(x, y) for x in range(4) for y in range(4)]
        agents = {f"a{i}": report() for i in range(4)}
        first = plan_assignments(
            SharedBeliefs(safe=cells, explored={(0, 0)}), agents, 4, 4
        )
        second = plan_assignments(
            SharedBeliefs(safe=cells[::-1], explored={(0, 0)}),
            dict(reversed(list(agents.items()))),
            4,
            4,
        )
        self.assertEqual(first, second)

    def test_unreachable_and_hazard_cells_are_ignored(self):
        beliefs = SharedBeliefs(
            safe=row(4) | {(3, 2)}, explored={(0, 0)}, hazards={(2, 0)}
        )
        plan = plan_assignments(beliefs, {"a": report(), "b": report()}, 4, 3)
        self.assertEqual(tasks(plan), {"a": (EXPLORE, (1, 0))})

    def test_blocked_tasks_are_removed_before_the_list_is_cut(self):
        # One agent keeps only one candidate, so the blocked one must not count.
        beliefs = SharedBeliefs(safe=row(4), explored={(0, 0)})
        blocked = [("a", EXPLORE, (1, 0)), ("a", EXPLORE, (2, 0))]
        plan = plan_assignments(beliefs, {"a": report()}, 4, 1, blocked=blocked)
        self.assertEqual(tasks(plan), {"a": (EXPLORE, (3, 0))})

    def test_agents_with_the_same_favorites_are_all_assigned(self):
        cells = {(x, y) for x in range(5) for y in range(5)}
        beliefs = SharedBeliefs(safe=cells, explored={(0, 0)})
        plan = plan_assignments(beliefs, {a: report() for a in "abcd"}, 5, 5)
        targets = [p.target_cell for p in plan.assignments.values()]
        self.assertEqual(len(set(targets)), 4)

    def test_matches_brute_force_over_all_tasks(self):
        rng = random.Random(1)
        cells = [(x, y) for x in range(4) for y in range(4)]
        for case in range(150):
            wumpuses = set(rng.sample(cells[1:], rng.randint(0, 2)))
            safe = set(cells) - wumpuses
            agents = {
                name: report(rng.choice(sorted(safe)), rng.choice(list(Direction)))
                for name in "abc"[: rng.randint(1, 3)]
            }
            occupied = {r.pos for r in agents.values()}
            open_cells = sorted(safe - occupied)
            frontiers = rng.sample(open_cells, rng.randint(0, min(8, len(open_cells))))
            hp = rng.randint(1, 2)
            beliefs = SharedBeliefs(
                safe=safe,
                explored=safe - set(frontiers),
                wumpus_targets={w: hp for w in wumpuses},
            )
            with self.subTest(case=case):
                plan = plan_assignments(beliefs, agents, 4, 4)
                got = tuple(
                    (a, p.target_cell, p.task_type.value)
                    for a, p in sorted(plan.assignments.items())
                )
                self.assertEqual(
                    (-len(got), plan.total_cost, got),
                    brute_force(safe, frontiers, wumpuses, hp, agents),
                )

    def test_no_tasks_once_team_gold_is_complete(self):
        for gold_in_beliefs, gold_reported in ((2, 0), (0, 2)):
            beliefs = SharedBeliefs(
                safe=row(3), team_gold_count=gold_in_beliefs, target_gold=2
            )
            plan = plan_assignments(
                beliefs, {"a": report(gold_count=gold_reported)}, 3, 1
            )
            self.assertEqual(plan.assignments, {})
            self.assertEqual(plan.unassigned, ("a",))

    def test_planner_does_not_import_the_world(self):
        tree = ast.parse(Path(planner.__file__).read_text(encoding="utf-8"))
        imported = {
            node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        }
        self.assertNotIn("src.environment.world", imported)


class HuntTests(unittest.TestCase):
    def test_two_slots_for_a_healthy_wumpus_one_for_a_wounded(self):
        agents = {name: report() for name in ("a", "b", "c")}
        for hp, hunters in ((3, 2), (2, 2), (1, 1), (0, 0)):
            beliefs = SharedBeliefs(
                safe=row(3), explored=row(3), wumpus_targets={(3, 0): hp}
            )
            plan = plan_assignments(beliefs, agents, 4, 1)
            self.assertEqual(len(plan.assignments), hunters, f"hp={hp}")

    def test_turns_toward_target_and_shoots(self):
        beliefs = SharedBeliefs(
            safe={(0, 0)}, explored={(0, 0)}, wumpus_targets={(0, 2): 1}
        )
        plan = plan_assignments(beliefs, {"a": report()}, 3, 3)
        self.assertEqual(
            plan.assignments["a"].actions, (Action.TURN_LEFT, Action.SHOOT)
        )

    def test_does_not_shoot_through_another_deduced_wumpus(self):
        beliefs = SharedBeliefs(
            safe={(0, 0)},
            explored={(0, 0)},
            wumpus_targets={(1, 0): 1, (3, 0): 1},
        )
        plan = plan_assignments(beliefs, {"a": report(), "b": report()}, 4, 1)
        self.assertEqual(tasks(plan), {"a": (HUNT, (1, 0))})

    def test_unarmed_agent_needs_resupply_permission(self):
        beliefs = SharedBeliefs(
            safe=row(3), explored=row(3), wumpus_targets={(3, 0): 1}
        )
        agents = {"a": report((2, 0), has_arrow=False)}
        self.assertEqual(plan_assignments(beliefs, agents, 4, 1).assignments, {})

        plan = plan_assignments(beliefs, agents, 4, 1, allow_arrow_resupply=True)
        hunt = plan.assignments["a"]
        self.assertEqual(hunt.route[:3], ((2, 0), (1, 0), (0, 0)))
        self.assertEqual(hunt.actions[-1], Action.SHOOT)
        # 2 turns, 2 moves home, 2 turns to face east again, 1 shot.
        self.assertEqual(hunt.cost, 7)

    def test_resupply_at_start_leaves_and_reenters(self):
        beliefs = SharedBeliefs(
            safe=row(2), explored=row(2), wumpus_targets={(2, 0): 1}
        )
        plan = plan_assignments(
            beliefs,
            {"a": report(has_arrow=False)},
            3,
            1,
            allow_arrow_resupply=True,
        )
        self.assertEqual(plan.assignments["a"].route[:3], ((0, 0), (1, 0), (0, 0)))

    def test_planned_actions_kill_the_wumpus_in_the_world(self):
        world = make_world(
            wumpuses={(2, 2)},
            agents=("a", "b"),
            wumpus_hp=2,
            allow_arrow_resupply=True,
        )
        safe = {(x, y) for x in range(4) for y in range(4)} - {(2, 2)}
        beliefs = SharedBeliefs(safe=safe, explored=safe, wumpus_targets={(2, 2): 2})
        agents = {
            "a": report(),
            "b": report(has_arrow=False),
        }
        world.agents["b"].has_arrow = False
        plan = plan_assignments(beliefs, agents, 4, 4, allow_arrow_resupply=True)

        for index in range(max(p.cost for p in plan.assignments.values())):
            world.step(
                {
                    agent_id: p.actions[index]
                    for agent_id, p in plan.assignments.items()
                    if index < p.cost
                }
            )
        self.assertEqual(world.wumpuses, set())
        self.assertTrue(all(a.alive for a in world.agents.values()))


class TeamPlannerTests(unittest.TestCase):
    def setUp(self):
        self.team = TeamPlanner(5, 1, heartbeat_ttl=2, abort_cooldown=3)
        self.beliefs = SharedBeliefs(safe=row(5), explored={(0, 0)})
        self.heartbeat("a", 1)
        self.heartbeat("b", 1)

    def heartbeat(self, agent_id, step, **state):
        self.team.observe([make_plan_message(agent_id, report(**state), step)])

    def test_plan_without_any_agent_is_empty(self):
        team = TeamPlanner(5, 1)
        plan = team.plan(self.beliefs, 0)
        self.assertEqual((plan.assignments, plan.unassigned), ({}, ()))

    def test_plan_after_every_agent_timed_out_is_empty(self):
        self.team.plan(self.beliefs, 1)
        plan = self.team.plan(self.beliefs, 10)
        self.assertEqual((plan.assignments, plan.unassigned), ({}, ()))

    def test_new_agent_or_gold_triggers_replanning(self):
        for name, state in (("c", {}), ("a", {"gold_count": 1})):
            with self.subTest(agent=name):
                first = self.team.plan(self.beliefs, 1)
                self.heartbeat(name, 1, **state)
                self.assertIsNot(self.team.plan(self.beliefs, 1), first)

    def test_older_plan_message_is_ignored(self):
        self.heartbeat("a", 3, pos=(2, 0))
        self.heartbeat("a", 2, pos=(1, 0))
        self.assertEqual(self.team.agents["a"].pos, (2, 0))

    def test_rejects_invalid_timing(self):
        for kwargs in ({"heartbeat_ttl": 0}, {"abort_cooldown": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                TeamPlanner(5, 1, **kwargs)

    def test_plan_is_reused_until_an_event(self):
        first = self.team.plan(self.beliefs, 1)
        self.heartbeat("a", 2, pos=(1, 0))  # progress along the route
        self.assertIs(self.team.plan(self.beliefs, 2), first)

        self.team.observe([make_replan_request_message("a", "bump", 2)])
        self.assertIsNot(self.team.plan(self.beliefs, 2), first)

    def test_changed_beliefs_arrow_or_route_trigger_replanning(self):
        changes = {
            "beliefs": lambda: None,
            "arrow": lambda: self.heartbeat("a", 2, has_arrow=False),
            "off route": lambda: self.heartbeat("a", 2, pos=(4, 0)),
        }
        for name, change in changes.items():
            with self.subTest(name):
                self.setUp()
                first = self.team.plan(self.beliefs, 1)
                change()
                beliefs = self.beliefs
                if name == "beliefs":
                    beliefs = SharedBeliefs(safe=row(4), explored={(0, 0)})
                self.assertIsNot(self.team.plan(beliefs, 2), first)

    def test_agent_dead_releases_at_once_and_marks_the_hazard(self):
        self.team.plan(self.beliefs, 1)
        self.team.observe(
            [
                Message("a", MessageType.AGENT_DEAD, {"pos": (2, 0)}, step=2),
                make_plan_message("a", report(), 1),  # late, must not revive
            ]
        )
        plan = self.team.plan(self.beliefs, 2)
        self.assertNotIn("a", self.team.agents)
        self.assertEqual(tasks(plan), {"b": (EXPLORE, (1, 0))})

    def test_silent_agent_times_out_and_may_return(self):
        self.heartbeat("b", 3)
        self.assertEqual(self.team.expire(3), [])
        self.assertEqual(self.team.expire(4), ["a"])
        plan = self.team.plan(self.beliefs, 4)
        self.assertEqual(plan.unassigned, ())
        self.assertEqual(list(plan.assignments), ["b"])

        self.heartbeat("a", 5)
        self.assertEqual(
            sorted(self.team.plan(self.beliefs, 5).assignments), ["a", "b"]
        )

    def test_any_message_counts_as_heartbeat(self):
        self.team.observe([Message("a", MessageType.CELL_PERCEPT, {}, step=3)])
        self.assertEqual(self.team.expire(4), ["b"])

    def test_abort_blocks_the_pair_until_the_cooldown_ends(self):
        target = self.team.plan(self.beliefs, 1).assignments["a"].target_cell
        self.team.observe([make_plan_abort_message("a", EXPLORE, target, "x", 1)])
        for step in (2, 3):
            self.heartbeat("a", step)
            self.heartbeat("b", step)
            plan = self.team.plan(self.beliefs, step)
            self.assertNotEqual(plan.assignments["a"].target_cell, target)

        self.heartbeat("a", 4)
        self.heartbeat("b", 4)
        plan = self.team.plan(self.beliefs, 4)
        self.assertEqual(plan.assignments["a"].target_cell, target)

    def test_done_frontier_is_not_assigned_again(self):
        target = self.team.plan(self.beliefs, 1).assignments["a"].target_cell
        self.team.observe([make_plan_done_message("a", EXPLORE, target, 1)])
        plan = self.team.plan(self.beliefs, 1)
        self.assertNotIn(target, [p.target_cell for p in plan.assignments.values()])

    def test_agents_with_own_planners_agree_over_the_bus(self):
        bus = MessageBus()
        states = {a: AgentState(a) for a in ("a", "b", "c")}
        planners = {a: TeamPlanner(5, 1) for a in states}
        for agent_id, team in planners.items():
            message = make_plan_message(agent_id, report(), step=0)
            bus.send(message)
            team.observe([message])  # the bus does not echo to the sender
        for agent_id, inbox in bus.deliver(states, step=1).items():
            planners[agent_id].observe(inbox)

        plans = [team.plan(self.beliefs, 1) for team in planners.values()]
        self.assertEqual(plans[0], plans[1])
        self.assertEqual(plans[0], plans[2])
        self.assertEqual(len(plans[0].assignments), 3)

    def test_plan_message_carries_remaining_route(self):
        assignment = self.team.plan(self.beliefs, 1).assignments["b"]
        message = make_plan_message("b", report((1, 0)), 2, assignment)
        self.assertEqual(message.msg_type, MessageType.PLAN)
        self.assertEqual(message.payload["target_cell"], assignment.target_cell)
        self.assertEqual(message.payload["route"], assignment.route[1:])


if __name__ == "__main__":
    unittest.main()
