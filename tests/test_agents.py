import unittest

import main
from src.communication.message_bus import Message, MessageBus, MessageType
from src.agents.multi_agent import LogicalMultiAgent
from src.agents.single_agent import LogicalSingleAgent
from src.environment.models import Action, Direction, Percept
from tests.helpers import (
    make_agent,
    make_multi_agent,
    make_world,
    observe,
    play,
)

MOVE = Action.MOVE_FORWARD
TURNS = (Action.TURN_LEFT, Action.TURN_RIGHT)


class PositionTrackingTests(unittest.TestCase):
    def test_turns_update_direction(self):
        a = make_agent()
        observe(a, last_action=Action.TURN_LEFT)
        self.assertEqual(a.direction, Direction.NORTH)
        observe(a, last_action=Action.TURN_RIGHT)
        observe(a, last_action=Action.TURN_RIGHT)
        self.assertEqual(a.direction, Direction.SOUTH)

    def test_move_updates_position_in_facing_direction(self):
        a = make_agent()
        observe(a, last_action=MOVE)
        self.assertEqual(a.pos, (1, 0))
        self.assertIn((1, 0), a.visited)

    def test_bump_keeps_position(self):
        a = make_agent()
        a.direction = Direction.WEST
        observe(a, Percept(bump=True), last_action=MOVE)
        self.assertEqual(a.pos, (0, 0))

    def test_grab_counts_gold_only_when_confirmed_by_percept(self):
        winner, loser = make_agent(), make_agent()
        observe(winner, Percept(grabbed_gold=True), last_action=Action.GRAB)
        observe(
            loser, Percept(glitter=False, grabbed_gold=False), last_action=Action.GRAB
        )
        self.assertEqual((winner.has_gold, winner.gold_count), (True, 1))
        self.assertEqual((loser.has_gold, loser.gold_count), (False, 0))

    def test_shoot_consumes_arrow(self):
        a = make_agent()
        a.shot_path = [(1, 0)]
        observe(a, last_action=Action.SHOOT)
        self.assertFalse(a.has_arrow)


class BreezeInferenceTests(unittest.TestCase):
    def test_no_breeze_clears_neighbors_of_pits(self):
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))
        self.assertTrue({(1, 0), (0, 1)} <= a.no_pit)
        self.assertEqual(a.possible_pits, set())

    def test_breeze_marks_unknown_neighbors_as_possible_pits(self):
        a = make_agent()
        observe(a, Percept(breeze=True), pos=(0, 0))
        self.assertEqual(a.possible_pits, {(1, 0), (0, 1)})
        self.assertIn((0, 0), a.breeze_positions)
        self.assertEqual(a.confirmed_pits, set())

    def test_breeze_does_not_make_neighbors_safe(self):
        a = make_agent()
        observe(a, Percept(breeze=True), pos=(0, 0))
        self.assertEqual(a.safe, {(0, 0)})

    def test_visiting_a_cell_removes_it_from_possible_pits(self):
        a = make_agent()
        observe(a, Percept(breeze=True), pos=(0, 0))
        observe(a, Percept(), pos=(1, 0))
        self.assertNotIn((1, 0), a.possible_pits)
        self.assertIn((1, 0), a.safe)

    def test_pit_is_confirmed_when_only_one_candidate_is_left(self):
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))  # (1,0), (0,1) clear
        observe(a, Percept(), pos=(1, 0))  # (2,0), (1,1) clear
        observe(a, Percept(), pos=(0, 1))  # (0,2) clear
        observe(a, Percept(breeze=True), pos=(1, 1))  # (2,1) or (1,2)
        self.assertEqual(a.possible_pits, {(2, 1), (1, 2)})
        self.assertEqual(a.confirmed_pits, set())

        observe(a, Percept(), pos=(2, 0))  # clears (2,1) -> (1,2) must be pit
        self.assertEqual(a.confirmed_pits, {(1, 2)})
        self.assertNotIn((2, 1), a.possible_pits)

    def test_corner_breeze_with_one_unknown_neighbor_confirms_pit(self):
        a = make_agent(width=3, height=1)
        observe(a, Percept(breeze=True), pos=(0, 0))
        self.assertEqual(a.confirmed_pits, {(1, 0)})


class StenchInferenceTests(unittest.TestCase):
    def test_no_stench_clears_neighbors_of_wumpus(self):
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))
        self.assertTrue({(1, 0), (0, 1)} <= a.no_wumpus)
        self.assertEqual(a.possible_wumpus, set())
        self.assertEqual(a.stench_positions, set())

    def test_stench_marks_unknown_neighbors_as_possible_wumpus(self):
        a = make_agent()
        observe(a, Percept(stench=True), pos=(0, 0))
        self.assertEqual(a.possible_wumpus, {(1, 0), (0, 1)})
        self.assertEqual(a.stench_positions, {(0, 0)})

    def test_later_stenchless_visit_clears_candidates(self):
        a = make_agent()
        observe(a, Percept(stench=True), pos=(0, 0))
        observe(a, Percept(), pos=(1, 0))  # no stench here -> (1,1), (2,0) clear
        observe(a, Percept(), pos=(0, 1))
        self.assertTrue({(1, 0), (0, 1), (1, 1), (2, 0)} <= a.no_wumpus)
        self.assertEqual({(1, 0), (0, 1)} & a.safe, {(1, 0), (0, 1)})

    def test_visiting_a_cell_removes_it_from_possible_wumpus(self):
        a = make_agent()
        observe(a, Percept(stench=True), pos=(0, 0))
        observe(a, Percept(), pos=(1, 0))
        self.assertNotIn((1, 0), a.possible_wumpus)

    def test_lethal_hit_clears_only_first_unknown_cell_on_shot_path(self):
        a = make_agent(width=4, height=4)
        a.no_wumpus.add((1, 0))
        a.stench_positions.add((3, 1))
        a.possible_wumpus.add((3, 0))
        a.shot_path = [(1, 0), (2, 0), (3, 0)]
        observe(
            a,
            Percept(stench=False, hit_wumpus=True, scream=True),
            pos=(0, 0),
            last_action=Action.SHOOT,
        )
        self.assertIn((2, 0), a.no_wumpus)
        self.assertNotIn((3, 0), a.no_wumpus)
        self.assertIn((3, 0), a.possible_wumpus)
        self.assertIn((3, 1), a.stench_positions)

    def test_stench_record_is_dropped_when_stench_disappears(self):
        a = make_agent()
        observe(a, Percept(stench=True), pos=(1, 1))
        observe(a, Percept(stench=False), pos=(1, 1))  # e.g. Wumpus got killed
        self.assertNotIn((1, 1), a.stench_positions)

    def test_miss_marks_whole_shot_path_wumpus_free(self):
        a = make_agent()
        a.shot_path = [(0, 1), (0, 2)]
        observe(
            a,
            Percept(stench=False, hit_wumpus=False, scream=True),
            last_action=Action.SHOOT,
        )
        # Another agent killed a Wumpus elsewhere; this agent's own arrow missed.
        self.assertIn((0, 1), a.no_wumpus)
        self.assertIn((0, 2), a.no_wumpus)

    def test_wounded_hit_keeps_shot_path_unknown_and_stench(self):
        # With the default wumpus_hp=1 (single-agent mode), the first hit kills
        # immediately, so this branch is exercised via a hand-built percept.
        a = make_agent()
        a.stench_positions.add((0, 0))
        a.shot_path = [(1, 0), (2, 0)]
        observe(
            a,
            Percept(stench=True, hit_wumpus=True, scream=False),
            last_action=Action.SHOOT,
        )
        self.assertNotIn((1, 0), a.no_wumpus)
        self.assertNotIn((2, 0), a.no_wumpus)
        self.assertIn((0, 0), a.stench_positions)

    def test_lethal_hit_marks_killed_cell_and_clears_stench(self):
        a = make_agent()
        a.stench_positions.add((0, 0))
        a.shot_path = [(1, 0), (2, 0), (3, 0)]
        observe(
            a,
            Percept(stench=False, hit_wumpus=True, scream=True),
            pos=(0, 0),
            last_action=Action.SHOOT,
        )
        self.assertIn((1, 0), a.no_wumpus)
        self.assertNotIn((0, 0), a.stench_positions)
        self.assertNotIn((1, 0), a.possible_wumpus)

    def test_foreign_scream_without_shooting_changes_nothing(self):
        a = make_agent()
        a.stench_positions.add((2, 2))
        observe(a, Percept(scream=True), pos=(0, 0), last_action=None)
        self.assertIn((2, 2), a.stench_positions)


class SafeCellDeductionTests(unittest.TestCase):
    def test_cell_is_safe_when_clear_of_pits_and_wumpus(self):
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))
        self.assertEqual(a.safe, {(0, 0), (1, 0), (0, 1)})

    def test_stench_alone_prevents_safety(self):
        a = make_agent()
        observe(a, Percept(stench=True), pos=(0, 0))
        self.assertEqual(a.safe, {(0, 0)})

    def test_breeze_alone_prevents_safety(self):
        a = make_agent()
        observe(a, Percept(breeze=True), pos=(0, 0))
        self.assertEqual(a.safe, {(0, 0)})

    def test_safe_cell_needs_both_facts_from_possibly_different_sources(self):
        a = make_agent()
        observe(a, Percept(breeze=True), pos=(0, 0))  # (1,0): wumpus-free only
        self.assertIn((1, 0), a.no_wumpus)
        self.assertNotIn((1, 0), a.no_pit)
        observe(a, Percept(), pos=(0, 1))  # no breeze at (0,1) doesn't help (1,0)
        self.assertNotIn((1, 0), a.safe)

    def test_safe_is_exactly_no_pit_intersect_no_wumpus_plus_current_cell(self):
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))
        observe(a, Percept(stench=True), pos=(1, 0))
        self.assertEqual(a.safe, (a.no_pit & a.no_wumpus) | {(0, 0), (1, 0)})
        self.assertNotIn((2, 0), a.safe)
        self.assertNotIn((1, 1), a.safe)


class PathfindingTests(unittest.TestCase):
    def test_find_path_goes_through_safe_cells(self):
        a = make_agent()
        a.safe = {(0, 0), (1, 0), (2, 0)}
        self.assertEqual(a._find_path((0, 0), {(2, 0)}), [(0, 0), (1, 0), (2, 0)])

    def test_find_path_to_current_cell_is_trivial(self):
        a = make_agent()
        self.assertEqual(a._find_path((0, 0), {(0, 0)}), [(0, 0)])

    def test_find_path_never_enters_unsafe_cells(self):
        a = make_agent()
        a.safe = {(0, 0), (0, 1), (1, 1), (2, 1), (2, 0)}  # (1, 0) is unknown
        path = a._find_path((0, 0), {(2, 0)})
        self.assertEqual(path, [(0, 0), (0, 1), (1, 1), (2, 1), (2, 0)])
        self.assertNotIn((1, 0), path)

    def test_find_path_returns_none_when_unreachable(self):
        a = make_agent()
        a.safe = {(0, 0), (2, 0)}
        self.assertIsNone(a._find_path((0, 0), {(2, 0)}))

    def test_find_path_prefers_shortest_route(self):
        a = make_agent()
        a.safe = {(x, y) for x in range(3) for y in range(3)}
        self.assertEqual(len(a._find_path((0, 0), {(2, 2)})), 5)

    def test_actions_for_straight_path(self):
        a = make_agent()
        self.assertEqual(a._path_to_actions([(0, 0), (1, 0), (2, 0)]), [MOVE, MOVE])

    def test_actions_for_quarter_turns(self):
        a = make_agent()  # facing EAST
        self.assertEqual(a._path_to_actions([(0, 0), (0, 1)]), [Action.TURN_LEFT, MOVE])
        a.pos = (0, 1)  # facing EAST, going south
        self.assertEqual(
            a._path_to_actions([(0, 1), (0, 0)]), [Action.TURN_RIGHT, MOVE]
        )

    def test_actions_for_u_turn_use_two_turns(self):
        a = make_agent()
        a.pos = (1, 0)
        actions = a._path_to_actions([(1, 0), (0, 0)])
        self.assertEqual(len(actions), 3)
        self.assertIn(actions[0], TURNS)
        self.assertEqual(actions[0], actions[1])
        self.assertEqual(actions[2], MOVE)

    def test_actions_for_path_with_corner(self):
        a = make_agent()
        self.assertEqual(
            a._path_to_actions([(0, 0), (1, 0), (1, 1)]),
            [MOVE, Action.TURN_LEFT, MOVE],
        )

    def test_executing_planned_actions_reaches_the_goal(self):
        a = make_agent()
        a.safe = {(0, 0), (1, 0), (1, 1), (0, 1)}
        path = a._find_path((0, 0), {(0, 1)})
        for action in a._path_to_actions(path):
            observe(a, last_action=action)
        self.assertEqual(a.pos, (0, 1))


class ActionPriorityTests(unittest.TestCase):
    def test_glitter_triggers_grab_and_drops_plan(self):
        a = make_agent()
        a.action_queue.extend([MOVE, MOVE])
        observe(a, Percept(glitter=True), pos=(0, 0))
        self.assertEqual(a.choose_action(), Action.GRAB)
        self.assertEqual(len(a.action_queue), 0)

    def test_explores_unvisited_safe_cell_first(self):
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))
        self.assertEqual(a.choose_action(), MOVE)  # facing EAST, (1, 0) is safe

    def test_target_reached_at_start_climbs(self):
        a = make_agent(target_gold=1)
        a.gold_count = 1
        observe(a, Percept(), pos=(0, 0))
        self.assertEqual(a.choose_action(), Action.CLIMB)

    def test_target_reached_away_from_start_heads_home(self):
        a = make_agent(target_gold=1)
        a.gold_count = 1
        a.direction = Direction.WEST
        observe(a, Percept(), pos=(1, 0))
        a.safe.add((0, 0))
        self.assertEqual(a.choose_action(), MOVE)

    def test_zero_target_climbs_immediately(self):
        a = make_agent(target_gold=0)
        observe(a, Percept(), pos=(0, 0))
        self.assertEqual(a.choose_action(), Action.CLIMB)

    def test_planned_queue_is_executed_in_order(self):
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))
        a.action_queue.extend([Action.TURN_LEFT, MOVE])
        self.assertEqual(a.choose_action(), Action.TURN_LEFT)
        self.assertEqual(a.choose_action(), MOVE)

    def test_takes_risk_at_even_odds_when_no_gold_yet(self):
        a = make_agent()
        observe(a, Percept(breeze=True), pos=(0, 0))
        # Two candidate pits -> danger 0.5 each, which is still acceptable.
        self.assertEqual(a.choose_action(), MOVE)

    def test_no_risk_once_gold_has_been_collected(self):
        a = make_agent(target_gold=2)
        a.gold_count = 1
        observe(a, Percept(breeze=True), pos=(0, 0))
        self.assertEqual(a.choose_action(), Action.CLIMB)

    def test_confirmed_pit_is_never_entered(self):
        a = make_agent(width=3, height=1)
        observe(a, Percept(breeze=True), pos=(0, 0))  # (1, 0) is a confirmed pit
        self.assertEqual(a.choose_action(), Action.CLIMB)

    def test_stuck_away_from_start_walks_home(self):
        a = make_agent(width=3, height=1)
        a.direction = Direction.WEST
        observe(a, Percept(), pos=(0, 0))
        observe(a, Percept(), pos=(1, 0))
        a.visited |= a.safe
        self.assertEqual(a.choose_action(), MOVE)


class FiringPositionTests(unittest.TestCase):
    def build_agent(self) -> LogicalSingleAgent:
        """Explored corner of a 4x4 board; the only Wumpus candidate is (2, 0).

        Percepts: (0,0) clear, (1,0) stench, (0,1) clear. The stench at (1,0)
        leaves (2,0) and (1,1) as candidates; the stenchless (0,1) clears (1,1).
        """
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))
        observe(a, Percept(stench=True), pos=(1, 0))
        observe(a, Percept(), pos=(0, 1))
        a.visited |= a.safe  # nothing left to explore
        self.assertEqual(a.possible_wumpus, {(2, 0)})
        return a

    def test_shoots_when_standing_in_line_and_facing_target(self):
        a = self.build_agent()
        a.pos, a.direction = (1, 0), Direction.EAST
        self.assertEqual(a.choose_action(), Action.SHOOT)
        self.assertEqual(a.shot_path, [(2, 0), (3, 0)])  # until the board's edge

    def test_turns_towards_target_before_shooting(self):
        a = self.build_agent()
        a.pos, a.direction = (1, 0), Direction.NORTH
        self.assertEqual(a.choose_action(), Action.TURN_RIGHT)
        a.direction = Direction.SOUTH
        a.action_queue.clear()
        self.assertEqual(a.choose_action(), Action.TURN_LEFT)

    def test_walks_to_firing_position_first(self):
        a = self.build_agent()
        a.pos, a.direction = (0, 1), Direction.EAST  # not in line with (2, 0)
        first = a.choose_action()
        self.assertIn(first, TURNS + (MOVE,))
        self.assertNotEqual(first, Action.SHOOT)

    def test_firing_position_can_be_in_the_targets_column(self):
        # Stench at (0,1); (1,1) and (0,0) are cleared by stenchless visits,
        # so (0,2) is the only candidate. (0,0) lies in its column.
        a = make_agent()
        observe(a, Percept(), pos=(0, 0))
        observe(a, Percept(), pos=(1, 0))
        observe(a, Percept(stench=True), pos=(0, 1))
        a.visited |= a.safe
        self.assertEqual(a.stench_positions, {(0, 1)})
        a.pos, a.direction = (0, 0), Direction.NORTH
        self.assertEqual(a.choose_action(), Action.SHOOT)
        self.assertEqual(a.shot_path, [(0, 1), (0, 2), (0, 3)])

    def test_never_shoots_without_arrow(self):
        a = self.build_agent()
        a.has_arrow = False
        a.pos, a.direction = (1, 0), Direction.EAST
        self.assertNotEqual(a.choose_action(), Action.SHOOT)

    def test_does_not_shoot_with_two_equally_likely_candidates(self):
        a = make_agent()
        observe(a, Percept(stench=True), pos=(0, 0))  # (1,0) and (0,1) possible
        a.visited |= a.safe
        self.assertNotEqual(a.choose_action(), Action.SHOOT)


class AntiCloningTests(unittest.TestCase):
    E, N, W, S = Direction.EAST, Direction.NORTH, Direction.WEST, Direction.SOUTH
    # Expected direction order per profile: below (x > y), on and above the diagonal.
    CELLS = {"below": (3, 1), "diagonal": (2, 2), "above": (1, 3)}
    EXPECTED = {
        E: {"below": (E, N, W, S), "diagonal": (E, N, W, S), "above": (E, N, W, S)},
        N: {"below": (N, E, S, W), "diagonal": (N, E, S, W), "above": (N, E, S, W)},
        W: {"below": (N, E, S, W), "diagonal": (E, N, S, W), "above": (E, N, S, W)},
        S: {"below": (N, E, W, S), "diagonal": (N, E, W, S), "above": (E, N, W, S)},
    }

    def agents(self, **kw):
        return {
            d: make_multi_agent(direction=d, width=10, height=10, **kw)
            for d in Direction
        }

    def test_neighbor_order_per_profile(self):
        for profile, agent in self.agents().items():
            for region, (x, y) in self.CELLS.items():
                with self.subTest(profile=profile, region=region):
                    expected = [
                        (x + d.value[0], y + d.value[1])
                        for d in self.EXPECTED[profile][region]
                    ]
                    self.assertEqual(agent._get_neighbors((x, y)), expected)

    def test_four_profiles_give_four_distinct_orders_but_same_set(self):
        orders = {tuple(a._get_neighbors((2, 2))) for a in self.agents().values()}
        self.assertEqual(len(orders), 4)
        self.assertEqual(len({frozenset(o) for o in orders}), 1)

    def test_first_neighbor_is_balanced_two_against_two(self):
        for cell in [(0, 0), (2, 2)]:
            with self.subTest(cell=cell):
                x, y = cell
                firsts = [a._get_neighbors(cell)[0] for a in self.agents().values()]
                self.assertEqual(firsts.count((x + 1, y)), 2)
                self.assertEqual(firsts.count((x, y + 1)), 2)

    def test_profile_is_independent_of_spawn_direction(self):
        agent = LogicalMultiAgent(
            "a", 10, 10, 1, direction=Direction.EAST, profile=Direction.WEST
        )
        self.assertEqual(agent.direction, Direction.EAST)
        self.assertEqual(agent._get_neighbors((3, 1))[0], (3, 2))  # north first

    def test_single_agent_order_is_unchanged(self):
        a = make_agent(width=10, height=10)
        self.assertEqual(a._get_neighbors((2, 2)), [(3, 2), (1, 2), (2, 3), (2, 1)])

    def test_default_spawn_moves_immediately_and_splits_two_against_two(self):
        targets = []
        for agent_id, profile, direction, _, _ in main.MULTI_AGENT_SPECS:
            with self.subTest(agent=agent_id):
                agent = LogicalMultiAgent(
                    agent_id, 10, 10, 2, direction=direction, profile=profile
                )
                observe(agent, Percept())
                self.assertEqual(agent.choose_action(), MOVE)
                observe(agent, Percept(), last_action=MOVE)
                targets.append(agent.pos)
        self.assertEqual(sorted(targets), [(0, 1), (0, 1), (1, 0), (1, 0)])

    def test_neighbors_stay_on_the_board(self):
        for d in Direction:
            agent = make_multi_agent(direction=d, width=3, height=3)
            for cell in [(0, 0), (2, 2), (0, 2), (2, 0), (1, 0)]:
                with self.subTest(direction=d, cell=cell):
                    for nx, ny in agent._get_neighbors(cell):
                        self.assertTrue(0 <= nx < 3 and 0 <= ny < 3)

    def test_corner_has_two_neighbors_for_every_orientation(self):
        for d in Direction:
            with self.subTest(direction=d):
                agent = make_multi_agent(direction=d)
                self.assertEqual(set(agent._get_neighbors((0, 0))), {(1, 0), (0, 1)})

    def test_initial_state_uses_given_start_and_direction(self):
        agent = make_multi_agent(direction=Direction.WEST)
        self.assertEqual(agent.pos, (0, 0))
        self.assertEqual(agent.direction, Direction.WEST)
        self.assertEqual(agent.visited, {(0, 0)})
        self.assertEqual(agent.safe, {(0, 0)})

    def test_orientation_diversifies_first_exploration_move(self):
        targets = {}
        for d in (Direction.EAST, Direction.NORTH):
            agent = make_multi_agent(direction=d)
            observe(agent, Percept())
            self.assertEqual(agent.choose_action(), MOVE)
            observe(agent, Percept(), last_action=MOVE)
            targets[d] = agent.pos
        self.assertEqual(targets, {Direction.EAST: (1, 0), Direction.NORTH: (0, 1)})

    def test_opposing_orientations_need_turns_before_first_step(self):
        west, south = (
            make_multi_agent(direction=d) for d in (Direction.WEST, Direction.SOUTH)
        )
        for agent in (west, south):
            observe(agent, Percept())
            self.assertIn(agent.choose_action(), TURNS)

    def test_neighbor_order_depends_on_profile_not_on_agent_id(self):
        a = make_multi_agent(
            direction=Direction.EAST, agent_id="agent_1", width=10, height=10
        )
        b = make_multi_agent(
            direction=Direction.EAST, agent_id="zzz", width=10, height=10
        )
        self.assertEqual(a._get_neighbors((2, 2)), b._get_neighbors((2, 2)))

    def test_inference_matches_single_agent(self):
        single, multi = make_agent(), make_multi_agent()
        for agent in (single, multi):
            observe(agent, Percept(breeze=True), pos=(0, 0))
        self.assertEqual(single.possible_pits, multi.possible_pits)
        self.assertEqual(single.safe, multi.safe)


class MultiAgentShotAndResupplyTests(unittest.TestCase):
    def agent(self, enabled=True):
        return LogicalMultiAgent("a", 4, 2, 1, allow_arrow_resupply=enabled)

    def test_nonlethal_and_lethal_hits_do_not_locate_target(self):
        for scream in (False, True):
            with self.subTest(scream=scream):
                a = self.agent()
                a.shot_path = [(1, 0), (2, 0), (3, 0)]
                a.stench_positions.add((2, 1))
                observe(
                    a,
                    Percept(stench=True, hit_wumpus=True, scream=scream),
                    last_action=Action.SHOOT,
                )
                self.assertEqual(
                    a.shot_observations, [((0, 0), Direction.EAST, True, scream)]
                )
                self.assertFalse(a.has_arrow)
                self.assertFalse({(1, 0), (2, 0), (3, 0)} & a.no_wumpus)
                self.assertIn((2, 1), a.stench_positions)

    def test_miss_clears_only_shot_ray(self):
        a = self.agent()
        a.shot_path = [(1, 0), (2, 0), (3, 0)]
        observe(a, Percept(stench=True), last_action=Action.SHOOT)
        self.assertTrue(set(a.shot_path) <= a.no_wumpus)
        self.assertNotIn((0, 1), a.no_wumpus)
        self.assertEqual(a.shot_observations, [((0, 0), Direction.EAST, False, False)])

    def test_plans_safe_return_and_resupplies_on_arrival(self):
        a = self.agent()
        a.pos, a.direction, a.has_arrow = (2, 0), Direction.WEST, False
        a.safe = {(0, 0), (1, 0), (2, 0)}
        a.shot_observations.append(((2, 0), Direction.EAST, True, False))
        a._wounded_candidates = {(3, 0)}
        self.assertEqual(a.choose_action(), MOVE)
        observe(a, Percept(stench=True), last_action=MOVE)
        self.assertFalse(a.has_arrow)
        self.assertEqual(a.choose_action(), MOVE)
        observe(a, Percept(stench=True), last_action=MOVE)
        self.assertEqual(a.pos, (0, 0))
        self.assertTrue(a.has_arrow)
        self.assertFalse(a._returning_for_arrow)

    def test_shooting_from_start_leaves_and_returns_for_resupply(self):
        w = make_world(width=3, height=2, wumpuses=[(1, 0)], agents=["a"], wumpus_hp=2)
        w.allow_arrow_resupply = True
        a = LogicalMultiAgent("a", 3, 2, 1, allow_arrow_resupply=True)
        # The northern cell has already been verified safe and visited.
        a.safe.add((0, 1))
        a.visited.add((0, 1))
        a.no_pit.add((0, 1))
        a.no_wumpus.add((0, 1))
        a.perceive(w.get_percept("a"))
        self.assertEqual(a.choose_action(), Action.SHOOT)
        a.perceive(w.step({"a": Action.SHOOT})["a"])
        self.assertFalse(a.has_arrow)
        self.assertEqual(a.shot_observations[-1], ((0, 0), Direction.EAST, True, False))

        positions = []
        for _ in range(8):
            action = a.choose_action()
            self.assertNotEqual(action, Action.CLIMB)
            percept = w.step({"a": action})["a"]
            a.perceive(percept)
            positions.append(a.pos)
            self.assertEqual(a.has_arrow, w.agents["a"].has_arrow)
            if a.has_arrow:
                break
        self.assertIn((0, 1), positions)
        self.assertEqual(a.pos, (0, 0))
        self.assertTrue(a.has_arrow)
        self.assertTrue(w.agents["a"].alive)

    def test_no_reload_excursion_without_safe_neighbor_or_attack_evidence(self):
        a = self.agent()
        a.has_arrow = False
        a.shot_observations.append(((0, 0), Direction.EAST, True, False))
        a._wounded_candidates = {(1, 0)}
        self.assertEqual(a.choose_action(), Action.CLIMB)
        self.assertFalse(a.action_queue)

        a.safe.add((0, 1))
        a.visited.add((0, 1))
        a.shot_observations.append(((0, 0), Direction.EAST, False, False))
        a._wounded_candidates.clear()
        self.assertEqual(a.choose_action(), Action.CLIMB)
        self.assertFalse(a.action_queue)

    def test_reliably_deduced_target_triggers_return(self):
        a = self.agent()
        a.pos, a.direction, a.has_arrow = (1, 0), Direction.WEST, False
        a.safe.add((1, 0))
        a.stench_positions.add((1, 0))
        a.last_percept = Percept(stench=True)
        a.no_wumpus.update({(0, 0), (1, 1)})
        self.assertEqual(a.choose_action(), MOVE)

    def test_deduced_target_resupply_continues_across_stench_free_cell(self):
        a = self.agent()
        a.pos, a.direction, a.has_arrow = (2, 0), Direction.WEST, False
        a.safe = {(0, 0), (1, 0), (2, 0)}
        a.visited = {(0, 0), (1, 0), (2, 0)}
        a.no_wumpus = {(0, 0), (1, 0), (2, 0), (2, 1)}
        a.stench_positions.add((2, 0))
        a.last_percept = Percept(stench=True)

        self.assertEqual(a.choose_action(), MOVE)
        observe(a, Percept(stench=False), last_action=MOVE)
        self.assertEqual(a.pos, (1, 0))
        self.assertTrue(a._returning_for_arrow)
        self.assertEqual(list(a.action_queue), [MOVE])

        self.assertEqual(a.choose_action(), MOVE)
        observe(a, Percept(stench=False), last_action=MOVE)
        self.assertEqual(a.pos, (0, 0))
        self.assertTrue(a.has_arrow)
        self.assertFalse(a._returning_for_arrow)

    def test_resupply_disabled_bump_and_standing_still(self):
        for enabled, pos, direction, percept, action in (
            (False, (1, 0), Direction.WEST, Percept(), MOVE),
            (True, (0, 0), Direction.WEST, Percept(bump=True), MOVE),
            (True, (0, 0), Direction.EAST, Percept(), Action.TURN_LEFT),
            (True, (0, 0), Direction.EAST, Percept(), None),
        ):
            with self.subTest(enabled=enabled, pos=pos, action=action):
                a = self.agent(enabled)
                a.pos, a.direction, a.has_arrow = pos, direction, False
                observe(a, percept, last_action=action)
                self.assertFalse(a.has_arrow)

    def test_no_safe_route_does_not_force_unsafe_movement(self):
        a = self.agent()
        a.pos, a.has_arrow = (2, 0), False
        a.safe = {(0, 0), (2, 0)}
        a.shot_observations.append(((2, 0), Direction.EAST, True, False))
        a._wounded_candidates = {(3, 0)}
        self.assertEqual(a.choose_action(), Action.NO_OP)
        self.assertFalse(a.action_queue)

    def test_bump_during_resupply_does_not_repeat_the_invalid_plan(self):
        a = self.agent()
        a.pos, a.direction, a.has_arrow = (1, 0), Direction.WEST, False
        a.safe.add((1, 0))
        a.shot_observations.append(((1, 0), Direction.EAST, True, False))
        a._wounded_candidates = {(3, 0)}
        self.assertEqual(a.choose_action(), MOVE)
        observe(a, Percept(bump=True, stench=True), last_action=MOVE)
        self.assertEqual(a.pos, (1, 0))
        self.assertFalse(a.has_arrow)
        self.assertEqual(a.choose_action(), Action.NO_OP)
        self.assertFalse(a.action_queue)

    def test_gold_and_escape_keep_priority(self):
        a = self.agent()
        a.pos, a.has_arrow = (1, 0), False
        a.safe.add((1, 0))
        a.shot_observations.append(((1, 0), Direction.EAST, True, False))
        a.last_percept = Percept(glitter=True)
        self.assertEqual(a.choose_action(), Action.GRAB)
        a.last_percept = Percept()
        a.gold_count = a.target_gold
        a.pos = (0, 0)
        self.assertEqual(a.choose_action(), Action.CLIMB)

    def test_environment_resupply_and_second_shot_episode(self):
        w = make_world(
            width=4,
            height=1,
            wumpuses=[(2, 0)],
            gold=[(3, 0)],
            agents=["a"],
            wumpus_hp=2,
        )
        w.allow_arrow_resupply = True
        a = LogicalMultiAgent("a", 4, 1, 1, allow_arrow_resupply=True)
        play(w, {"a": a})
        self.assertTrue(w.agents["a"].escaped)
        self.assertEqual(w.agents["a"].gold_count, 1)
        self.assertEqual(
            [(hit, scream) for _, _, hit, scream in a.shot_observations],
            [(True, False), (True, True)],
        )

    def test_setup_passes_world_resupply_setting(self):
        world, agents, _ = main._setup_world_and_agents(seed=1, mode="multi")
        self.assertTrue(world.allow_arrow_resupply)
        self.assertTrue(all(a.allow_arrow_resupply for a in agents.values()))

    def test_nonlethal_at_blocked_start_retreats_instead_of_timeout(self):
        w = make_world(width=2, height=1, wumpuses=[(1, 0)], agents=["a"], wumpus_hp=2)
        w.allow_arrow_resupply = True
        a = LogicalMultiAgent("a", 2, 1, 1, allow_arrow_resupply=True)
        play(w, {"a": a})
        self.assertTrue(w.agents["a"].escaped)
        self.assertTrue(w.agents["a"].alive)
        self.assertEqual(w.step_count, 2)
        self.assertEqual(a.shot_observations, [((0, 0), Direction.EAST, True, False)])

    def test_unreachable_resupply_allows_other_safe_exploration(self):
        a = self.agent()
        a.pos, a.direction, a.has_arrow = (2, 0), Direction.EAST, False
        a.safe = {(0, 0), (2, 0), (3, 0)}
        a.visited = {(0, 0), (2, 0)}
        a._wounded_candidates = {(3, 1)}
        self.assertEqual(a.choose_action(), MOVE)
        self.assertEqual(a._unavailable_resupply, ((2, 0), frozenset(a.safe)))

    def test_other_agent_kill_and_fresh_percept_invalidate_wounded_candidate(self):
        w = make_world(
            width=2, height=1, wumpuses=[(1, 0)], agents=["a", "b"], wumpus_hp=2
        )
        w.allow_arrow_resupply = True
        a = LogicalMultiAgent("a", 2, 1, 1, allow_arrow_resupply=True)
        a.perceive(w.get_percept("a"))
        self.assertEqual(a.choose_action(), Action.SHOOT)
        p = w.step({"a": Action.SHOOT})
        a.perceive(p["a"])
        self.assertEqual(a._wounded_candidates, {(1, 0)})
        self.assertTrue(a._has_attack_evidence())
        p = w.step({"a": Action.NO_OP, "b": Action.SHOOT})
        self.assertTrue(p["b"].scream)
        self.assertFalse(p["a"].scream)
        self.assertFalse(p["a"].hit_wumpus)
        self.assertFalse(p["a"].stench)
        a.last_action = Action.NO_OP
        a.perceive(p["a"])
        self.assertEqual(a.shot_observations, [((0, 0), Direction.EAST, True, False)])
        self.assertFalse(a._wounded_candidates)
        self.assertFalse(a._has_attack_evidence())

    def test_confirmed_first_target_excludes_cells_behind_it(self):
        w = make_world(
            width=4, height=1, wumpuses=[(2, 0)], agents=["a", "b"], wumpus_hp=2
        )
        w.allow_arrow_resupply = True
        a = LogicalMultiAgent("a", 4, 1, 1, allow_arrow_resupply=True)
        b = LogicalMultiAgent("b", 4, 1, 1, allow_arrow_resupply=True)
        a.perceive(w.get_percept("a"))
        b.perceive(w.get_percept("b"))
        self.assertEqual(a.choose_action(), MOVE)
        a.perceive(w.step({"a": MOVE})["a"])
        self.assertTrue(a.last_percept.stench)
        self.assertEqual(set(a._get_neighbors(a.pos)) - a.no_wumpus, {(2, 0)})
        self.assertEqual(a.choose_action(), Action.SHOOT)
        p = w.step({"a": Action.SHOOT})
        self.assertTrue(p["a"].hit_wumpus)
        self.assertFalse(p["a"].scream)
        a.perceive(p["a"])
        self.assertEqual(a._wounded_candidates, {(2, 0)})

        b.last_action = Action.SHOOT
        p = w.step({"a": Action.NO_OP, "b": Action.SHOOT})
        self.assertTrue(p["b"].scream)
        self.assertFalse(p["a"].scream)
        self.assertFalse(p["a"].hit_wumpus)
        self.assertFalse(p["a"].stench)
        a.last_action = Action.NO_OP
        a.perceive(p["a"])
        b.perceive(p["b"])
        self.assertFalse(a._wounded_candidates)
        self.assertFalse(a._has_attack_evidence())
        self.assertEqual(a.choose_action(), MOVE)
        self.assertFalse(a._returning_for_arrow)

    def test_historical_confirmation_behind_unknown_does_not_identify_hit(self):
        w = make_world(
            width=5, height=2, wumpuses=[(2, 0), (3, 0)], agents=["a"], wumpus_hp=2
        )
        a = LogicalMultiAgent("a", 5, 2, 1, allow_arrow_resupply=True)
        a.perceive(w.get_percept("a"))
        # An older stench would have had (3, 0) as its sole candidate; it
        # cannot rule out a nearer Wumpus and may have become stale.
        a.stench_positions.add((3, 1))
        a.no_wumpus.update({(2, 1), (4, 1)})
        self.assertEqual(set(a._get_neighbors((3, 1))) - a.no_wumpus, {(3, 0)})
        a.shot_path = [(1, 0), (2, 0), (3, 0), (4, 0)]
        a.last_action = Action.SHOOT
        p = w.step({"a": Action.SHOOT})["a"]
        self.assertTrue(p.hit_wumpus)
        self.assertFalse(p.scream)
        a.perceive(p)
        self.assertIn((2, 0), a._wounded_candidates)
        self.assertIn((3, 0), a._wounded_candidates)

    def test_stench_free_percept_does_not_clear_entire_ambiguous_ray(self):
        w = make_world(
            width=4, height=1, wumpuses=[(3, 0)], agents=["a", "b"], wumpus_hp=2
        )
        a = LogicalMultiAgent("a", 4, 1, 1, allow_arrow_resupply=True)
        a.perceive(w.get_percept("a"))
        a.shot_path = [(1, 0), (2, 0), (3, 0)]
        a.last_action = Action.SHOOT
        p = w.step({"a": Action.SHOOT})
        self.assertTrue(p["a"].hit_wumpus)
        self.assertFalse(p["a"].stench)
        a.perceive(p["a"])
        self.assertEqual(a._wounded_candidates, {(2, 0), (3, 0)})
        p = w.step({"a": Action.NO_OP, "b": Action.SHOOT})
        self.assertFalse(p["a"].scream)
        a.last_action = Action.NO_OP
        a.perceive(p["a"])
        self.assertEqual(a._wounded_candidates, {(2, 0), (3, 0)})
        self.assertTrue(a._has_attack_evidence())

    def test_new_evidence_cancels_in_progress_resupply_plan(self):
        w = make_world(
            width=3, height=1, wumpuses=[(2, 0)], agents=["a", "b"], wumpus_hp=2
        )
        w.allow_arrow_resupply = True
        a = LogicalMultiAgent("a", 3, 1, 1, allow_arrow_resupply=True)
        a.perceive(w.get_percept("a"))
        self.assertEqual(a.choose_action(), MOVE)
        a.perceive(w.step({"a": MOVE})["a"])
        self.assertEqual(a.choose_action(), Action.SHOOT)
        a.perceive(w.step({"a": Action.SHOOT})["a"])
        turn = a.choose_action()
        self.assertIn(turn, TURNS)
        self.assertTrue(a._returning_for_arrow)
        self.assertTrue(a.action_queue)
        p = w.step({"a": turn, "b": Action.SHOOT})
        self.assertTrue(p["b"].scream)
        self.assertFalse(p["a"].scream)
        a.perceive(p["a"])
        self.assertFalse(a._wounded_candidates)
        self.assertFalse(a._returning_for_arrow)
        self.assertFalse(a.action_queue)

    def test_attack_route_observes_teammate_kill_before_shooting(self):
        w = make_world(width=3, height=2, wumpuses=[(2, 0)], agents=["a", "b"])
        a = LogicalMultiAgent("a", 3, 2, 1)
        b = LogicalMultiAgent("b", 3, 2, 1)
        a.perceive(w.get_percept("a"))
        b.perceive(w.get_percept("b"))

        def move_agent(agent, action):
            agent.last_action = action
            percepts = w.step({agent.agent_id: action})
            agent.perceive(percepts[agent.agent_id])

        # Both agents independently observe the stench and visit (1, 1).
        for action in (MOVE, Action.TURN_LEFT, MOVE):
            move_agent(a, action)
        for action in (
            MOVE,
            Action.TURN_LEFT,
            MOVE,
            Action.TURN_LEFT,
            MOVE,
            Action.TURN_LEFT,
            MOVE,
            Action.TURN_LEFT,
        ):
            move_agent(b, action)
        self.assertIn((1, 0), a.stench_positions)
        a.visited.update(a.safe)
        b.visited.update(b.safe)
        turn = a.choose_action()
        self.assertEqual(turn, Action.TURN_RIGHT)
        self.assertEqual(list(a.action_queue), [MOVE])
        self.assertEqual(b.choose_action(), Action.SHOOT)

        percepts = w.step({"a": turn, "b": Action.SHOOT})
        self.assertTrue(percepts["b"].scream)
        self.assertFalse(percepts["a"].scream)
        a.perceive(percepts["a"])
        b.perceive(percepts["b"])
        # A is not adjacent to the target yet and cannot know it died.
        self.assertNotIn((2, 0), a.no_wumpus)
        self.assertEqual(list(a.action_queue), [MOVE])
        self.assertEqual(a.choose_action(), MOVE)
        percepts = w.step({"a": MOVE})
        a.perceive(percepts["a"])
        self.assertEqual(a.pos, (2, 1))
        self.assertFalse(percepts["a"].stench)
        self.assertIn((2, 0), a.no_wumpus)
        self.assertFalse(a.action_queue)

        # The route ends at the first firing position; new evidence prevents
        # a shot. The safe movement there is not an invalid or repeated action.
        actions = []
        while not w.is_done():
            action = a.choose_action()
            actions.append(action)
            percepts = w.step({"a": action, "b": Action.CLIMB})
            if w.agents["a"].alive and not w.agents["a"].escaped:
                a.perceive(percepts["a"])
        self.assertNotIn(Action.SHOOT, actions)
        self.assertTrue(w.agents["a"].escaped)
        self.assertLess(w.step_count, w.max_steps)


class IntegrationTests(unittest.TestCase):
    def test_collects_gold_and_escapes_on_empty_board(self):
        world = make_world(width=3, height=1, gold=[(2, 0)], agents=["a1"])
        play(world, {"a1": make_agent(width=3, height=1)})
        state = world.agents["a1"]
        self.assertTrue(state.escaped)
        self.assertEqual(state.gold_count, 1)
        self.assertEqual(state.score, 1000 - world.step_count)

    def test_retreats_when_no_gold_exists(self):
        world = make_world(width=3, height=3, agents=["a1"])
        play(world, {"a1": make_agent(width=3, height=3, target_gold=0)})
        state = world.agents["a1"]
        self.assertTrue(state.escaped)
        self.assertEqual(state.score, -1)

    def test_refuses_to_cross_a_confirmed_pit(self):
        world = make_world(
            width=3, height=1, pits=[(1, 0)], gold=[(2, 0)], agents=["a1"]
        )
        play(world, {"a1": make_agent(width=3, height=1)})
        state = world.agents["a1"]
        self.assertTrue(state.alive and state.escaped)
        self.assertEqual(state.gold_count, 0)

    def test_kills_blocking_wumpus_then_collects_gold(self):
        world = make_world(
            width=3, height=1, wumpuses=[(1, 0)], gold=[(2, 0)], agents=["a1"]
        )
        play(world, {"a1": make_agent(width=3, height=1)})
        state = world.agents["a1"]
        self.assertEqual(world.wumpuses, set())
        self.assertTrue(state.alive and state.escaped)
        self.assertEqual(state.gold_count, 1)
        self.assertEqual(state.score, 1000 - 10 - world.step_count)

    def test_two_agents_share_a_world_and_both_escape(self):
        world = make_world(
            width=3, height=1, gold=[(2, 0)], agents=["a1", "a2"], seed=2
        )
        agents = {
            "a1": make_multi_agent(agent_id="a1", width=3, height=1, target_gold=1),
            "a2": make_multi_agent(agent_id="a2", width=3, height=1, target_gold=1),
        }
        play(world, agents)
        self.assertTrue(world.is_done())
        self.assertEqual(world.gold, set())
        self.assertTrue(all(s.alive for s in world.agents.values()))
        self.assertEqual(sum(s.gold_count for s in world.agents.values()), 1)


def _run_default_episode(seed, multi):
    from src.environment.world import WumpusWorld

    config = main.MULTI_WORLD_CONFIG if multi else main.SINGLE_WORLD_CONFIG
    world = WumpusWorld(**config, seed=seed)
    target = len(world.gold)
    agents = {}
    if not multi:
        world.register_agent("agent_1", direction=Direction.EAST)
        agents["agent_1"] = LogicalSingleAgent(
            "agent_1", world.width, world.height, target
        )
        return world, agents
    for agent_id, profile, direction, _, _ in main.MULTI_AGENT_SPECS:
        world.register_agent(agent_id, direction=direction)
        agents[agent_id] = LogicalMultiAgent(
            agent_id,
            world.width,
            world.height,
            target,
            direction=direction,
            profile=profile,
            allow_arrow_resupply=world.allow_arrow_resupply,
        )
    return world, agents


class InvariantAndDeterminismTests(unittest.TestCase):
    SEEDS = range(40)

    def test_single_agent_never_marks_a_hazard_as_safe(self):
        violations = []

        def check(world, agents):
            for aid, agent in agents.items():
                state = world.agents[aid]
                if not state.alive or state.escaped:
                    continue
                bad = agent.safe & (world.pits | world.wumpuses)
                if bad:
                    violations.append((world.step_count, aid, sorted(bad)))

        for seed in self.SEEDS:
            violations.clear()
            world, agents = _run_default_episode(seed, multi=False)
            play(world, agents, before_step=check)
            with self.subTest(seed=seed):
                self.assertEqual(violations, [])

    def test_episodes_always_terminate_in_a_consistent_state(self):
        for seed in self.SEEDS:
            for multi in (False, True):
                with self.subTest(seed=seed, multi=multi):
                    world, agents = _run_default_episode(seed, multi)
                    play(world, agents)
                    self.assertTrue(world.is_done())
                    self.assertLessEqual(world.step_count, world.max_steps)
                    for state in world.agents.values():
                        self.assertFalse(state.escaped and not state.alive)

    def test_same_seed_gives_identical_outcome(self):
        def outcome(seed, multi):
            world, agents = _run_default_episode(seed, multi)
            play(world, agents)
            return (
                world.step_count,
                {
                    aid: (s.position, s.alive, s.escaped, s.gold_count, s.score)
                    for aid, s in world.agents.items()
                },
            )

        for seed in (0, 1, 2, 3):
            for multi in (False, True):
                with self.subTest(seed=seed, multi=multi):
                    self.assertEqual(outcome(seed, multi), outcome(seed, multi))


def _run_variant_b_episode(seed, before_step=None):
    from src.environment.world import WumpusWorld

    world = WumpusWorld(**main.MULTI_WORLD_CONFIG, seed=seed)
    target = len(world.gold)
    bus = MessageBus()
    agents = {}
    for agent_id, profile, direction, _, _ in main.MULTI_AGENT_SPECS:
        world.register_agent(agent_id, direction=direction)
        agents[agent_id] = LogicalMultiAgent(
            agent_id,
            world.width,
            world.height,
            target,
            direction=direction,
            profile=profile,
            allow_arrow_resupply=world.allow_arrow_resupply,
        )

    percepts = {aid: world.get_percept(aid) for aid in agents}
    for aid, agent in agents.items():
        agent.perceive(percepts[aid])
        for msg in agent.drain_outbox(step=0):
            bus.send(msg)
    for aid, msgs in bus.deliver(world.agents, step=1).items():
        agents[aid].receive_messages(msgs)

    while not world.is_done():
        if before_step:
            before_step(world, agents)
        actions = {
            aid: agent.choose_action()
            for aid, agent in agents.items()
            if world.agents[aid].alive and not world.agents[aid].escaped
        }
        previously_alive = {aid for aid, s in world.agents.items() if s.alive}
        percepts = world.step(actions)
        for aid, agent in agents.items():
            state = world.agents[aid]
            if aid in previously_alive and not state.alive:
                bus.send(
                    Message(
                        sender_id=aid,
                        msg_type=MessageType.AGENT_DEAD,
                        payload={"pos": state.position},
                        step=world.step_count,
                    )
                )
            elif state.alive and not state.escaped:
                agent.perceive(percepts[aid])
                for msg in agent.drain_outbox(step=world.step_count):
                    bus.send(msg)
        for aid, msgs in bus.deliver(world.agents, step=world.step_count + 1).items():
            agents[aid].receive_messages(msgs)

    return world, agents, bus


class VariantBCommunicationTests(unittest.TestCase):
    def test_outbox_emits_cell_percept_on_first_visit_and_stench_change_only(self):
        a = make_multi_agent(agent_id="a")
        observe(a, Percept(breeze=False, stench=True), pos=(0, 0))
        msgs = a.drain_outbox(step=0)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].msg_type, MessageType.CELL_PERCEPT)
        self.assertEqual(
            msgs[0].payload, {"pos": (0, 0), "breeze": False, "stench": True}
        )
        self.assertEqual(a.drain_outbox(step=0), [])

        observe(a, Percept(breeze=False, stench=True), last_action=Action.TURN_LEFT)
        self.assertEqual(a.drain_outbox(step=1), [])

        observe(a, Percept(breeze=False, stench=False), last_action=Action.NO_OP)
        changed = a.drain_outbox(step=2)
        self.assertEqual(len(changed), 1)
        self.assertEqual(
            changed[0].payload, {"pos": (0, 0), "breeze": False, "stench": False}
        )

        observe(a, Percept(breeze=False, stench=False), last_action=Action.NO_OP)
        self.assertEqual(a.drain_outbox(step=3), [])

    def test_receive_cell_percept_updates_beliefs_and_ignores_stale_stench_and_self(
        self,
    ):
        a = make_multi_agent(agent_id="a")
        self_msg = Message(
            sender_id="a",
            msg_type=MessageType.CELL_PERCEPT,
            payload={"pos": (2, 2), "breeze": False, "stench": False},
            step=1,
        )
        stench_msg = Message(
            sender_id="b",
            msg_type=MessageType.CELL_PERCEPT,
            payload={"pos": (1, 0), "breeze": False, "stench": True},
            step=1,
        )
        a.receive_messages([self_msg, stench_msg])
        self.assertNotIn((2, 2), a.team_visited)
        self.assertIn((1, 0), a.team_visited)
        self.assertNotIn((1, 0), a.visited)
        self.assertIn((1, 0), a.safe)
        self.assertIn((1, 0), a.stench_positions)

        clear_msg = Message(
            sender_id="c",
            msg_type=MessageType.CELL_PERCEPT,
            payload={"pos": (1, 0), "breeze": False, "stench": False},
            step=2,
        )
        stale_msg = Message(
            sender_id="b",
            msg_type=MessageType.CELL_PERCEPT,
            payload={"pos": (1, 0), "breeze": False, "stench": True},
            step=1,
        )
        a.receive_messages([clear_msg])
        a.receive_messages([stale_msg])
        self.assertNotIn((1, 0), a.stench_positions)
        self.assertTrue({(2, 0), (1, 1)} <= a.no_wumpus)

    def test_shot_result_emission_handles_all_outcomes_and_killed_cell(self):
        cases = [
            (Percept(hit_wumpus=False, scream=True), "miss"),
            (Percept(hit_wumpus=True, scream=False), "hit"),
            (Percept(hit_wumpus=True, scream=True), "kill"),
        ]
        for percept, expected in cases:
            with self.subTest(expected=expected):
                a = make_multi_agent(agent_id="a", width=4, height=1)
                a.shot_path = [(1, 0), (2, 0), (3, 0)]
                observe(a, percept, last_action=Action.SHOOT)
                shot_msgs = [
                    m
                    for m in a.drain_outbox(step=1)
                    if m.msg_type == MessageType.SHOT_RESULT
                ]
                self.assertEqual(len(shot_msgs), 1)
                self.assertEqual(
                    shot_msgs[0].payload,
                    {
                        "shooter_pos": (0, 0),
                        "direction": Direction.EAST,
                        "result": expected,
                        "killed_cell": None,
                    },
                )

        # Unique confirmed target on ray emits killed_cell and clears neighbor stench.
        b = make_multi_agent(agent_id="b", width=4, height=1)
        b.no_wumpus.add((1, 0))
        b.stench_positions.add((1, 0))
        b.shot_path = [(1, 0), (2, 0), (3, 0)]
        observe(
            b,
            Percept(stench=False, hit_wumpus=True, scream=True),
            last_action=Action.SHOOT,
        )
        shot_msgs = [
            m for m in b.drain_outbox(step=1) if m.msg_type == MessageType.SHOT_RESULT
        ]
        self.assertEqual(len(shot_msgs), 1)
        self.assertEqual(
            shot_msgs[0].payload,
            {
                "shooter_pos": (0, 0),
                "direction": Direction.EAST,
                "result": "kill",
                "killed_cell": (2, 0),
            },
        )
        self.assertIn((2, 0), b.no_wumpus)
        self.assertNotIn((1, 0), b.stench_positions)

        empty = make_multi_agent(agent_id="a", width=4, height=1)
        empty.has_arrow = False
        observe(empty, Percept(), last_action=Action.SHOOT)
        shot_msgs = [
            m
            for m in empty.drain_outbox(step=1)
            if m.msg_type == MessageType.SHOT_RESULT
        ]
        self.assertEqual(shot_msgs, [])

    def test_receive_shot_result_conservative_inference(self):
        a = make_multi_agent(agent_id="a", width=5, height=1)
        a.receive_messages(
            [
                Message(
                    sender_id="b",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (0, 0),
                        "direction": Direction.EAST,
                        "result": "hit",
                        "killed_cell": None,
                    },
                    step=1,
                )
            ]
        )
        self.assertEqual(a.no_wumpus, {(0, 0)})
        self.assertEqual(len(a.team_shot_observations), 1)

        # Without killed_cell, a kill does not clear cells on the ray and queues re-observation.
        a.no_wumpus.add((1, 0))
        a.safe.add((1, 0))
        a.stench_positions.add((1, 0))
        a.receive_messages(
            [
                Message(
                    sender_id="b",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (0, 0),
                        "direction": Direction.EAST,
                        "result": "kill",
                        "killed_cell": None,
                    },
                    step=2,
                )
            ]
        )
        self.assertNotIn((2, 0), a.no_wumpus)
        self.assertIn((1, 0), a.stench_positions)
        self.assertEqual(list(a.action_queue), [MOVE])

        # With explicit killed_cell, only that cell is cleared and its neighbor stench dropped.
        a.receive_messages(
            [
                Message(
                    sender_id="b",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (0, 0),
                        "direction": Direction.EAST,
                        "result": "kill",
                        "killed_cell": (2, 0),
                    },
                    step=3,
                )
            ]
        )
        self.assertIn((2, 0), a.no_wumpus)
        self.assertNotIn((3, 0), a.no_wumpus)
        self.assertNotIn((4, 0), a.no_wumpus)
        self.assertNotIn((1, 0), a.stench_positions)

        a.receive_messages(
            [
                Message(
                    sender_id="c",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (0, 0),
                        "direction": Direction.EAST,
                        "result": "miss",
                        "killed_cell": None,
                    },
                    step=4,
                )
            ]
        )
        self.assertTrue({(1, 0), (2, 0), (3, 0), (4, 0)} <= a.no_wumpus)

    def test_simultaneous_kills_and_post_kill_percept_do_not_clear_second_cell(self):
        a = make_multi_agent(agent_id="a", width=5, height=1)
        a.no_wumpus.add((1, 0))
        a.receive_messages(
            [
                Message(
                    sender_id="d",
                    msg_type=MessageType.CELL_PERCEPT,
                    payload={"pos": (2, 0), "breeze": False, "stench": True},
                    step=1,
                ),
                Message(
                    sender_id="b",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (0, 0),
                        "direction": Direction.EAST,
                        "result": "kill",
                        "killed_cell": None,
                    },
                    step=1,
                ),
                Message(
                    sender_id="c",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (1, 0),
                        "direction": Direction.EAST,
                        "result": "kill",
                        "killed_cell": None,
                    },
                    step=1,
                ),
            ]
        )
        self.assertIn((2, 0), a.no_wumpus)
        self.assertIn((2, 0), a.stench_positions)
        self.assertNotIn((3, 0), a.no_wumpus)

    def test_simultaneous_kills_on_different_rays(self):
        a = make_multi_agent(agent_id="a", width=4, height=4, target_gold=1)
        a.safe.update({(0, 0), (1, 0), (0, 1)})
        a.no_wumpus.update({(0, 0), (1, 0), (0, 1)})
        a.stench_positions.update({(1, 0), (0, 1)})

        a.receive_messages(
            [
                Message(
                    sender_id="b",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (0, 0),
                        "direction": Direction.EAST,
                        "result": "kill",
                        "killed_cell": (2, 0),
                    },
                    step=1,
                ),
                Message(
                    sender_id="c",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (0, 0),
                        "direction": Direction.NORTH,
                        "result": "kill",
                        "killed_cell": None,
                    },
                    step=1,
                ),
            ]
        )

        # Explicit kill on EAST ray clears only (2, 0) and drops neighbor stench at (1, 0).
        self.assertIn((2, 0), a.no_wumpus)
        self.assertNotIn((3, 0), a.no_wumpus)
        self.assertNotIn((1, 0), a.stench_positions)

        # Ambiguous kill on NORTH ray clears nothing and queues re-observation for (0, 1).
        self.assertNotIn((0, 2), a.no_wumpus)
        self.assertNotIn((0, 3), a.no_wumpus)
        self.assertIn((0, 1), a.stench_positions)
        self.assertEqual(list(a.action_queue), [Action.TURN_LEFT, MOVE])

    def test_ambiguous_kill_with_clear_front_cell_keeps_next_cell_unsafe(self):
        # Regression for the seed=16 failure pattern: (1, 5) is clear, (1, 6) has a live Wumpus.
        a = make_multi_agent(agent_id="a", width=10, height=10, target_gold=2)
        a.no_wumpus.update({(1, 4), (1, 5)})
        a.no_pit.update({(1, 5), (1, 6)})
        a.safe.update({(1, 4), (1, 5)})

        a.receive_messages(
            [
                Message(
                    sender_id="b",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (1, 4),
                        "direction": Direction.NORTH,
                        "result": "kill",
                        "killed_cell": None,
                    },
                    step=1,
                )
            ]
        )
        self.assertNotIn((1, 6), a.no_wumpus)
        self.assertNotIn((1, 6), a.safe)

        # An explicit kill elsewhere on the ray must still leave (1, 6) untouched.
        a.receive_messages(
            [
                Message(
                    sender_id="c",
                    msg_type=MessageType.SHOT_RESULT,
                    payload={
                        "shooter_pos": (0, 7),
                        "direction": Direction.EAST,
                        "result": "kill",
                        "killed_cell": (1, 7),
                    },
                    step=2,
                )
            ]
        )
        self.assertIn((1, 7), a.no_wumpus)
        self.assertNotIn((1, 6), a.no_wumpus)
        self.assertNotIn((1, 6), a.safe)

    def test_seed_16_variant_b_never_marks_hazard_safe(self):
        violations = []

        def check(world, agents):
            for aid, agent in agents.items():
                state = world.agents[aid]
                if not state.alive or state.escaped:
                    continue
                bad = agent.safe & (world.pits | world.wumpuses)
                if bad:
                    violations.append((world.step_count, aid, sorted(bad)))

        world, _, _ = _run_variant_b_episode(seed=16, before_step=check)
        self.assertEqual(violations, [])
        self.assertTrue(world.is_done())

    def test_gold_picked_tracks_team_gold_deduplicates_and_triggers_return(self):
        a = make_multi_agent(agent_id="a", width=4, height=1, target_gold=2)
        observe(a, Percept(), pos=(0, 0))
        a.drain_outbox(step=0)
        observe(a, Percept(glitter=True), pos=(1, 0))
        self.assertEqual(a.choose_action(), Action.GRAB)
        observe(a, Percept(grabbed_gold=True), last_action=Action.GRAB)
        gold_msgs = [
            m for m in a.drain_outbox(step=1) if m.msg_type == MessageType.GOLD_PICKED
        ]
        self.assertEqual([m.payload for m in gold_msgs], [{"pos": (1, 0)}])

        b = make_multi_agent(agent_id="b", width=4, height=1, target_gold=2)
        b.pos = (2, 0)
        b.direction = Direction.WEST
        b.safe = {(0, 0), (1, 0), (2, 0), (3, 0)}
        b.visited = {(0, 0), (2, 0)}
        b.action_queue.extend([Action.TURN_LEFT, MOVE])
        b.receive_messages(
            [
                Message("a", MessageType.GOLD_PICKED, {"pos": (1, 0)}, step=1),
                Message("a", MessageType.GOLD_PICKED, {"pos": (1, 0)}, step=2),
                Message("c", MessageType.GOLD_PICKED, {"pos": (3, 0)}, step=2),
                Message("a", MessageType.AGENT_DEAD, {"pos": (1, 0)}, step=3),
            ]
        )
        self.assertEqual(b.gold_count, 0)
        self.assertEqual(b.team_gold_count, 2)
        self.assertFalse(b.action_queue)
        self.assertEqual(b.choose_action(), Action.NO_OP)

        c = make_multi_agent(agent_id="c", width=4, height=1, target_gold=2)
        c.pos = (2, 0)
        c.direction = Direction.WEST
        c.safe = {(0, 0), (1, 0), (2, 0), (3, 0)}
        c.visited = {(0, 0), (2, 0)}
        c.receive_messages(
            [
                Message("a", MessageType.GOLD_PICKED, {"pos": (1, 0)}, step=1),
                Message("b", MessageType.GOLD_PICKED, {"pos": (3, 0)}, step=2),
            ]
        )
        self.assertEqual(c.choose_action(), MOVE)

    def test_agent_dead_marks_permanent_hazard_and_excludes_from_movement_and_risk(
        self,
    ):
        a = make_multi_agent(agent_id="a", width=3, height=2, target_gold=1)
        observe(a, Percept(breeze=True), pos=(0, 0))
        a.receive_messages(
            [Message("b", MessageType.AGENT_DEAD, {"pos": (1, 0)}, step=1)]
        )
        self.assertIn((1, 0), a.hazards)
        self.assertNotIn((1, 0), a.safe)
        self.assertIsNone(a._find_path((0, 0), {(1, 0)}))
        self.assertEqual(a._risk_move_path(), [(0, 0), (0, 1)])

        a.receive_messages(
            [
                Message(
                    "c",
                    MessageType.SHOT_RESULT,
                    {
                        "shooter_pos": (0, 0),
                        "direction": Direction.EAST,
                        "result": "miss",
                    },
                    step=2,
                )
            ]
        )
        self.assertNotIn((1, 0), a.safe)
        self.assertIn((1, 0), a.hazards)

    def test_team_visited_exploration_and_risk_moves_restricted_by_own_gold(self):
        a = make_multi_agent(agent_id="a", width=3, height=2, target_gold=1)
        observe(a, Percept(), pos=(0, 0))
        a.receive_messages(
            [
                Message(
                    "b",
                    MessageType.CELL_PERCEPT,
                    {"pos": (1, 0), "breeze": False, "stench": False},
                    step=1,
                )
            ]
        )
        self.assertIn((1, 0), a.team_visited)
        self.assertNotIn((1, 0), a.visited)
        self.assertNotIn((1, 0), a._explore_targets())
        self.assertIn((0, 1), a._explore_targets())

        r = make_multi_agent(agent_id="r", width=3, height=2, target_gold=2)
        observe(r, Percept(), pos=(0, 0))
        r.receive_messages(
            [
                Message(
                    "b",
                    MessageType.CELL_PERCEPT,
                    {"pos": (1, 0), "breeze": True, "stench": False},
                    step=1,
                ),
                Message("b", MessageType.GOLD_PICKED, {"pos": (2, 1)}, step=1),
            ]
        )
        self.assertEqual(r.gold_count, 0)
        self.assertEqual(r.team_gold_count, 1)
        self.assertEqual(r._risk_move_path(), [(0, 0), (1, 0), (2, 0)])

        r.gold_count = 1
        self.assertIsNone(r._risk_move_path())

    def test_variant_b_bus_integration_preserves_safety_and_determinism(self):
        violations = []

        def check(world, agents):
            for aid, agent in agents.items():
                state = world.agents[aid]
                if not state.alive or state.escaped:
                    continue
                bad = agent.safe & (world.pits | world.wumpuses)
                if bad:
                    violations.append((world.step_count, aid, sorted(bad)))

        for seed in range(40):
            violations.clear()
            world, agents, bus = _run_variant_b_episode(seed, before_step=check)
            with self.subTest(seed=seed):
                self.assertEqual(violations, [])
                self.assertTrue(world.is_done())
                self.assertLessEqual(world.step_count, world.max_steps)
                for state in world.agents.values():
                    self.assertFalse(state.escaped and not state.alive)
                if seed < 4:
                    w2, _, b2 = _run_variant_b_episode(seed)
                    self.assertEqual(world.step_count, w2.step_count)
                    self.assertEqual(bus.message_count, b2.message_count)
                    self.assertEqual(
                        {
                            aid: (s.position, s.alive, s.escaped, s.gold_count, s.score)
                            for aid, s in world.agents.items()
                        },
                        {
                            aid: (s.position, s.alive, s.escaped, s.gold_count, s.score)
                            for aid, s in w2.agents.items()
                        },
                    )


if __name__ == "__main__":
    unittest.main()
