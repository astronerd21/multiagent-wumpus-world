import unittest

import main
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
        # The current World removes a Wumpus on the first hit, so hit_wumpus
        # without scream cannot occur there. The agent still handles it, so
        # the branch is exercised via a hand-built percept.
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

    world = WumpusWorld(
        width=10, height=10, pit_prob=0.1, num_wumpuses=3, num_gold=2, seed=seed
    )
    target = len(world.gold)
    agents = {}
    if not multi:
        world.register_agent("agent_1", direction=Direction.EAST)
        agents["agent_1"] = LogicalSingleAgent("agent_1", 10, 10, target)
        return world, agents
    for agent_id, profile, direction, _, _ in main.MULTI_AGENT_SPECS:
        world.register_agent(agent_id, direction=direction)
        agents[agent_id] = LogicalMultiAgent(
            agent_id, 10, 10, target, direction=direction, profile=profile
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


if __name__ == "__main__":
    unittest.main()
