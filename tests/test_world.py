import unittest

from src.environment.models import Action, Direction, Percept
from src.environment.world import WumpusWorld
from tests.helpers import make_world

MOVE = Action.MOVE_FORWARD


class DirectionTests(unittest.TestCase):
    def test_turn_left_sequence(self):
        self.assertEqual(Direction.EAST.turn_left(), Direction.NORTH)
        self.assertEqual(Direction.NORTH.turn_left(), Direction.WEST)
        self.assertEqual(Direction.WEST.turn_left(), Direction.SOUTH)
        self.assertEqual(Direction.SOUTH.turn_left(), Direction.EAST)

    def test_turn_right_sequence(self):
        self.assertEqual(Direction.EAST.turn_right(), Direction.SOUTH)
        self.assertEqual(Direction.SOUTH.turn_right(), Direction.WEST)
        self.assertEqual(Direction.WEST.turn_right(), Direction.NORTH)
        self.assertEqual(Direction.NORTH.turn_right(), Direction.EAST)

    def test_four_turns_and_opposite_turns_are_identity(self):
        for d in Direction:
            with self.subTest(direction=d):
                self.assertEqual(d.turn_left().turn_left().turn_left().turn_left(), d)
                self.assertEqual(
                    d.turn_right().turn_right().turn_right().turn_right(), d
                )
                self.assertEqual(d.turn_left().turn_right(), d)


class ConstructionTests(unittest.TestCase):
    def test_invalid_world_config_raises_value_error(self):
        invalid_configs = [
            {"width": 0},
            {"width": -3},
            {"height": 0},
            {"height": -2},
            {"pit_prob": -0.01},
            {"pit_prob": 1.01},
            {"num_wumpuses": -1},
            {"num_gold": -1},
            {"wumpus_hp": 0},
            {"wumpus_hp": -1},
        ]
        for kwargs in invalid_configs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    WumpusWorld(**kwargs)

    def test_boundary_valid_world_configs_succeed(self):
        world = WumpusWorld(
            width=1, height=1, pit_prob=0.0, num_wumpuses=0, num_gold=0, seed=1
        )
        self.assertEqual((world.width, world.height), (1, 1))

        full = WumpusWorld(
            width=3, height=3, pit_prob=1.0, num_wumpuses=0, num_gold=0, seed=1
        )
        self.assertEqual(len(full.pits), 8)  # every cell except (0, 0)

    def test_start_cell_is_always_free(self):
        for seed in range(50):
            with self.subTest(seed=seed):
                w = WumpusWorld(
                    width=5,
                    height=5,
                    pit_prob=0.5,
                    num_wumpuses=3,
                    num_gold=2,
                    seed=seed,
                )
                self.assertNotIn((0, 0), w.pits)
                self.assertNotIn((0, 0), w.wumpuses)
                self.assertNotIn((0, 0), w.gold)

    def test_hazards_and_gold_never_share_a_cell(self):
        for seed in range(50):
            with self.subTest(seed=seed):
                w = WumpusWorld(
                    width=6,
                    height=6,
                    pit_prob=0.2,
                    num_wumpuses=3,
                    num_gold=3,
                    seed=seed,
                )
                self.assertFalse(w.pits & w.wumpuses)
                self.assertFalse(w.pits & w.gold)
                self.assertFalse(w.wumpuses & w.gold)

    def test_same_seed_generates_same_world(self):
        kwargs = dict(width=8, height=8, pit_prob=0.2, num_wumpuses=2, num_gold=2)
        a, b = WumpusWorld(**kwargs, seed=123), WumpusWorld(**kwargs, seed=123)
        self.assertEqual((a.pits, a.wumpuses, a.gold), (b.pits, b.wumpuses, b.gold))

    def test_requested_counts_are_respected_when_space_allows(self):
        w = WumpusWorld(
            width=6, height=6, pit_prob=0.0, num_wumpuses=3, num_gold=2, seed=5
        )
        self.assertEqual(len(w.wumpuses), 3)
        self.assertEqual(len(w.gold), 2)

    def test_gold_is_capped_by_free_cells(self):
        w = WumpusWorld(
            width=3, height=1, pit_prob=0.0, num_wumpuses=0, num_gold=5, seed=1
        )
        self.assertEqual(len(w.gold), 2)  # only (1, 0) and (2, 0) are available

    def test_max_steps_scales_with_board_size(self):
        self.assertEqual(make_world(width=3, height=2).max_steps, 60)

    def test_register_agent_validation(self):
        w = make_world(agents=["a1"])
        with self.assertRaises(ValueError):
            w.register_agent("a1")  # duplicate id
        with self.assertRaises(ValueError):
            w.register_agent("a2", start_pos=(1, 1))  # not the start cell
        self.assertEqual(set(w.agents), {"a1"})

    def test_default_world_rules(self):
        world = WumpusWorld()
        self.assertEqual(world.wumpus_hp, 1)
        self.assertFalse(world.allow_arrow_resupply)

    def test_multi_agent_world_rules(self):
        world = WumpusWorld(
            wumpus_hp=2,
            allow_arrow_resupply=True,
        )
        self.assertEqual(world.wumpus_hp, 2)
        self.assertTrue(world.allow_arrow_resupply)


class NeighborAndPerceptTests(unittest.TestCase):
    def test_neighbors_corner_edge_and_center(self):
        w = make_world(width=4, height=4)
        self.assertEqual(set(w.get_neighbors((0, 0))), {(1, 0), (0, 1)})
        self.assertEqual(set(w.get_neighbors((3, 3))), {(2, 3), (3, 2)})
        self.assertEqual(set(w.get_neighbors((2, 0))), {(1, 0), (3, 0), (2, 1)})
        self.assertEqual(set(w.get_neighbors((1, 1))), {(0, 1), (2, 1), (1, 0), (1, 2)})

    def test_neighbors_of_single_cell_world_is_empty(self):
        self.assertEqual(make_world(width=1, height=1).get_neighbors((0, 0)), [])

    def test_breeze_only_next_to_pit(self):
        w = make_world(pits=[(1, 0)], agents=["a"])
        self.assertTrue(w.get_percept("a").breeze)
        self.assertFalse(w.get_percept("a").stench)

        far = make_world(pits=[(3, 3)], agents=["a"])
        self.assertFalse(far.get_percept("a").breeze)

    def test_diagonal_pit_gives_no_breeze(self):
        w = make_world(pits=[(1, 1)], agents=["a"])
        self.assertFalse(w.get_percept("a").breeze)

    def test_stench_only_next_to_wumpus(self):
        w = make_world(wumpuses=[(0, 1)], agents=["a"])
        self.assertTrue(w.get_percept("a").stench)
        self.assertFalse(w.get_percept("a").breeze)

        far = make_world(wumpuses=[(3, 3)], agents=["a"])
        self.assertFalse(far.get_percept("a").stench)

    def test_glitter_only_on_gold_cell(self):
        w = make_world(gold=[(0, 0)], agents=["a"])
        self.assertTrue(w.get_percept("a").glitter)
        neighbor_gold = make_world(gold=[(1, 0)], agents=["a"])
        self.assertFalse(neighbor_gold.get_percept("a").glitter)

    def test_percepts_are_per_agent_position(self):
        w = make_world(pits=[(1, 0)], gold=[(0, 1)], agents=["a", "b"])
        w.agents["b"].position = (0, 1)
        self.assertTrue(w.get_percept("a").breeze)
        self.assertFalse(w.get_percept("a").glitter)
        self.assertTrue(w.get_percept("b").glitter)

    def test_dead_or_escaped_agents_get_empty_percept(self):
        w = make_world(pits=[(1, 0)], gold=[(0, 0)], agents=["dead", "gone"])
        w.agents["dead"].alive = False
        w.agents["gone"].escaped = True
        self.assertEqual(w.get_percept("dead"), Percept())
        self.assertEqual(w.get_percept("gone"), Percept())


class MovementTests(unittest.TestCase):
    def test_move_forward_updates_position_and_costs_one(self):
        w = make_world(agents=["a"])
        w.step({"a": MOVE})
        self.assertEqual(w.agents["a"].position, (1, 0))
        self.assertEqual(w.agents["a"].score, -1)

    def test_turns_change_direction_and_cost_one(self):
        w = make_world(agents=["a"])
        w.step({"a": Action.TURN_LEFT})
        self.assertEqual(w.agents["a"].direction, Direction.NORTH)
        w.step({"a": Action.TURN_RIGHT})
        w.step({"a": Action.TURN_RIGHT})
        self.assertEqual(w.agents["a"].direction, Direction.SOUTH)
        self.assertEqual(w.agents["a"].score, -3)
        self.assertEqual(w.agents["a"].position, (0, 0))

    def test_wall_bump_keeps_position(self):
        w = make_world(agents=["a"])
        w.agents["a"].direction = Direction.WEST
        percepts = w.step({"a": MOVE})
        self.assertTrue(percepts["a"].bump)
        self.assertEqual(w.agents["a"].position, (0, 0))
        self.assertTrue(w.agents["a"].alive)

    def test_bump_flag_only_for_the_bumping_agent(self):
        w = make_world(agents=["a", "b"])
        w.agents["a"].direction = Direction.WEST
        percepts = w.step({"a": MOVE, "b": MOVE})
        self.assertTrue(percepts["a"].bump)
        self.assertFalse(percepts["b"].bump)

    def test_bump_does_not_persist_to_next_step(self):
        w = make_world(agents=["a"])
        w.agents["a"].direction = Direction.WEST
        w.step({"a": MOVE})
        percepts = w.step({"a": Action.TURN_RIGHT})
        self.assertFalse(percepts["a"].bump)

    def test_walking_into_pit_or_wumpus_kills(self):
        for name, kwargs in (
            ("pit", {"pits": [(1, 0)]}),
            ("wumpus", {"wumpuses": [(1, 0)]}),
        ):
            with self.subTest(hazard=name):
                w = make_world(agents=["a"], **kwargs)
                w.step({"a": MOVE})
                self.assertFalse(w.agents["a"].alive)
                self.assertEqual(w.agents["a"].score, -1 - 1000)

    def test_dead_agent_actions_are_ignored(self):
        w = make_world(pits=[(1, 0)], agents=["a"])
        w.step({"a": MOVE})
        score = w.agents["a"].score
        w.step({"a": MOVE})
        self.assertEqual(w.agents["a"].score, score)
        self.assertEqual(w.agents["a"].position, (1, 0))

    def test_no_op_is_free_but_advances_time(self):
        w = make_world(agents=["a"])
        w.step({"a": Action.NO_OP})
        self.assertEqual(w.agents["a"].score, 0)
        self.assertEqual(w.step_count, 1)

    def test_unknown_agent_ids_are_ignored(self):
        w = make_world(agents=["a"])
        percepts = w.step({"ghost": MOVE})
        self.assertEqual(set(percepts), {"a"})
        self.assertEqual(w.agents["a"].score, 0)


class ArrowTests(unittest.TestCase):
    def test_individual_shot_feedback_is_not_broadcast(self):
        world = make_world(wumpuses=[(2, 0)])
        world.register_agent("a1", direction=Direction.EAST)
        world.register_agent("a2", direction=Direction.NORTH)

        percepts = world.step({"a1": Action.SHOOT, "a2": Action.SHOOT})

        self.assertTrue(percepts["a1"].hit_wumpus)
        self.assertTrue(percepts["a1"].scream)
        self.assertFalse(percepts["a2"].hit_wumpus)
        self.assertFalse(percepts["a2"].scream)

    def test_two_hits_reduce_health_then_kill_and_remove_stench(self):
        w = make_world(wumpuses=[(1, 0)], agents=["a", "b", "observer"], wumpus_hp=2)
        first = w.step({"a": Action.SHOOT})
        self.assertTrue(first["a"].hit_wumpus)
        self.assertFalse(first["a"].scream)
        self.assertTrue(first["a"].stench)
        self.assertEqual(w._wumpus_health[(1, 0)], 1)
        self.assertIn((1, 0), w.wumpuses)
        second = w.step({"b": Action.SHOOT})
        self.assertTrue(second["b"].hit_wumpus)
        self.assertTrue(second["b"].scream)
        self.assertFalse(second["b"].stench)
        self.assertNotIn((1, 0), w.wumpuses)
        self.assertNotIn((1, 0), w._wumpus_health)
        for agent_id in ("a", "observer"):
            self.assertFalse(second[agent_id].hit_wumpus)
            self.assertFalse(second[agent_id].scream)

    def test_generated_wumpuses_have_configured_health(self):
        w = WumpusWorld(pit_prob=0, num_wumpuses=3, wumpus_hp=2, seed=4)
        self.assertEqual(w._wumpus_health, {pos: 2 for pos in w.wumpuses})

    def test_manually_placed_health_damage_and_cleanup(self):
        w = make_world(wumpuses=[(1, 0), (3, 0)], agents=["a", "b"], wumpus_hp=2)
        self.assertEqual(w._wumpus_health, {(1, 0): 2, (3, 0): 2})
        p = w.step({"a": Action.SHOOT})
        self.assertTrue(p["a"].hit_wumpus)
        self.assertFalse(p["a"].scream)
        self.assertEqual(w._wumpus_health, {(1, 0): 1, (3, 0): 2})
        p = w.step({"b": Action.SHOOT})
        self.assertTrue(p["b"].scream)
        self.assertEqual(w.wumpuses, {(3, 0)})
        self.assertEqual(w._wumpus_health, {(3, 0): 2})

    def test_simultaneous_shots_hit_same_wumpus_before_damage(self):
        for remaining_health in (1, 2):
            for reverse in (False, True):
                with self.subTest(health=remaining_health, reverse=reverse):
                    w = make_world(wumpuses=[(1, 0), (3, 0)], agents=["a", "b", "observer"], wumpus_hp=2)
                    w._wumpus_health[(1, 0)] = remaining_health
                    actions = [("a", Action.SHOOT), ("b", Action.SHOOT)]
                    p = w.step(dict(reversed(actions) if reverse else actions))
                    for agent in ("a", "b"):
                        self.assertTrue(p[agent].hit_wumpus)
                        self.assertTrue(p[agent].scream)
                        self.assertFalse(w.agents[agent].has_arrow)
                        self.assertEqual(w.agents[agent].score, -11)
                    self.assertFalse(p["observer"].hit_wumpus)
                    self.assertFalse(p["observer"].scream)
                    self.assertEqual(w.wumpuses, {(3, 0)})

    def test_shot_percept_does_not_expose_position(self):
        w = make_world(wumpuses=[(2, 0)], agents=["a"])
        p = w.step({"a": Action.SHOOT})["a"]
        self.assertTrue(p.hit_wumpus)
        self.assertEqual(set(vars(p)), {
            "stench", "breeze", "glitter", "bump", "scream", "grabbed_gold", "hit_wumpus"
        })
        self.assertTrue(all(isinstance(value, bool) for value in vars(p).values()))

    def test_classic_one_hp_hit_is_lethal(self):
        w = make_world(wumpuses=[(1, 0)], agents=["a"])
        p = w.step({"a": Action.SHOOT})["a"]
        self.assertTrue(p.hit_wumpus)
        self.assertTrue(p.scream)
        self.assertFalse(p.stench)
        self.assertFalse(w.wumpuses)

    def test_resupply_only_when_entering_start_and_enabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                w = make_world(agents=["a"])
                w.allow_arrow_resupply = enabled
                w.step({"a": Action.SHOOT})
                w.step({"a": MOVE})
                w.step({"a": Action.TURN_LEFT})
                w.step({"a": Action.TURN_LEFT})
                w.step({"a": MOVE})
                self.assertEqual(w.agents["a"].position, (0, 0))
                self.assertEqual(w.agents["a"].has_arrow, enabled)
                self.assertEqual(w.agents["a"].score, -15)

    def test_no_resupply_while_remaining_at_start(self):
        w = make_world(agents=["a"])
        w.allow_arrow_resupply = True
        w.step({"a": Action.SHOOT})
        w.step({"a": MOVE})
        w.step({"a": Action.TURN_LEFT})
        w.step({"a": Action.TURN_LEFT})
        w.step({"a": MOVE})
        self.assertTrue(w.agents["a"].has_arrow)
        w.step({"a": Action.SHOOT})
        self.assertFalse(w.agents["a"].has_arrow)
        for action in (Action.NO_OP, Action.TURN_LEFT, MOVE, Action.GRAB):
            # Move west into the wall without re-entering the start.
            if action == MOVE:
                w.agents["a"].direction = Direction.WEST
            w.step({"a": action})
            self.assertEqual(w.agents["a"].position, (0, 0))
            self.assertFalse(w.agents["a"].has_arrow)

    def test_hit_removes_wumpus_and_costs_eleven(self):
        w = make_world(wumpuses=[(2, 0)], agents=["a"])
        w.step({"a": Action.SHOOT})
        self.assertNotIn((2, 0), w.wumpuses)
        self.assertEqual(w.agents["a"].score, -1 - 10)
        self.assertFalse(w.agents["a"].has_arrow)

    def test_miss_gives_neither_hit_nor_scream(self):
        w = make_world(wumpuses=[(0, 3)], agents=["a"])  # not in line of fire
        percepts = w.step({"a": Action.SHOOT})
        self.assertFalse(percepts["a"].hit_wumpus)
        self.assertFalse(percepts["a"].scream)
        self.assertEqual(w.wumpuses, {(0, 3)})
        self.assertFalse(w.agents["a"].has_arrow)  # arrow is spent anyway

    def test_arrow_only_kills_first_wumpus_in_line(self):
        w = make_world(wumpuses=[(1, 0), (3, 0)], agents=["a"])
        w.step({"a": Action.SHOOT})
        self.assertEqual(w.wumpuses, {(3, 0)})

    def test_arrow_flies_over_empty_cells_and_pits(self):
        w = make_world(pits=[(1, 0)], wumpuses=[(3, 0)], agents=["a"])
        percepts = w.step({"a": Action.SHOOT})
        self.assertTrue(percepts["a"].hit_wumpus)

    def test_arrow_follows_facing_direction(self):
        w = make_world(wumpuses=[(0, 2)], agents=["a"])
        w.step({"a": Action.TURN_LEFT})  # EAST -> NORTH
        percepts = w.step({"a": Action.SHOOT})
        self.assertTrue(percepts["a"].hit_wumpus)

    def test_turns_of_one_agent_do_not_affect_anothers_shot(self):
        w = make_world(wumpuses=[(0, 2)], agents=["turner", "shooter"])
        w.agents["shooter"].direction = Direction.NORTH
        percepts = w.step({"turner": Action.TURN_LEFT, "shooter": Action.SHOOT})
        self.assertTrue(percepts["shooter"].hit_wumpus)
        self.assertEqual(w.agents["turner"].direction, Direction.NORTH)

    def test_second_shot_without_arrow_has_no_effect(self):
        w = make_world(agents=["a"])
        w.step({"a": Action.SHOOT})
        w.wumpuses = {(2, 0)}
        w._wumpus_health = {(2, 0): w.wumpus_hp}
        percepts = w.step({"a": Action.SHOOT})
        self.assertFalse(percepts["a"].hit_wumpus)
        self.assertEqual(w.wumpuses, {(2, 0)})
        self.assertEqual(w.agents["a"].score, -1 - 10 - 1)  # no second penalty

    def test_scream_does_not_persist_to_next_step(self):
        w = make_world(wumpuses=[(2, 0)], agents=["a"])
        w.step({"a": Action.SHOOT})
        percepts = w.step({"a": Action.TURN_LEFT})
        self.assertFalse(percepts["a"].scream)

    def test_shots_resolve_before_movements(self):
        # B walks into the Wumpus' cell in the same step that A kills it.
        w = make_world(wumpuses=[(1, 0)], agents=["a", "b"])
        w.step({"a": Action.SHOOT, "b": MOVE})
        self.assertTrue(w.agents["b"].alive)
        self.assertEqual(w.agents["b"].position, (1, 0))

    def test_without_the_shot_the_same_move_is_fatal(self):
        w = make_world(wumpuses=[(1, 0)], agents=["a", "b"])
        w.step({"a": Action.NO_OP, "b": MOVE})
        self.assertFalse(w.agents["b"].alive)


class GoldTests(unittest.TestCase):
    def test_grab_collects_gold_and_removes_it(self):
        w = make_world(gold=[(0, 0)], agents=["a"])
        percepts = w.step({"a": Action.GRAB})
        self.assertTrue(percepts["a"].grabbed_gold)
        self.assertTrue(w.agents["a"].has_gold)
        self.assertEqual(w.agents["a"].gold_count, 1)
        self.assertEqual(w.gold, set())
        self.assertFalse(percepts["a"].glitter)  # nothing left to glitter

    def test_grab_without_gold_does_nothing(self):
        w = make_world(agents=["a"])
        percepts = w.step({"a": Action.GRAB})
        self.assertFalse(percepts["a"].grabbed_gold)
        self.assertFalse(w.agents["a"].has_gold)
        self.assertEqual(w.agents["a"].gold_count, 0)

    def test_simultaneous_gold_grab_is_independent_of_dict_order(self):
        def run_grab(action_order):
            world = make_world(gold=[(0, 0)], agents=["agent_a", "agent_b"], seed=7)
            percepts = world.step(action_order)
            return (
                percepts["agent_a"].grabbed_gold,
                percepts["agent_b"].grabbed_gold,
            )

        res1 = run_grab({"agent_a": Action.GRAB, "agent_b": Action.GRAB})
        res2 = run_grab({"agent_b": Action.GRAB, "agent_a": Action.GRAB})

        self.assertEqual(res1, res2)
        self.assertEqual(sum(res1), 1)  # exactly one agent gets the gold

    def test_loser_of_gold_conflict_gets_nothing(self):
        w = make_world(gold=[(0, 0)], agents=["a", "b"], seed=3)
        w.step({"a": Action.GRAB, "b": Action.GRAB})
        counts = sorted(s.gold_count for s in w.agents.values())
        self.assertEqual(counts, [0, 1])
        self.assertEqual(sorted(s.has_gold for s in w.agents.values()), [False, True])

    def test_both_winners_can_be_either_agent_across_seeds(self):
        winners = set()
        for seed in range(30):
            w = make_world(gold=[(0, 0)], agents=["a", "b"], seed=seed)
            p = w.step({"a": Action.GRAB, "b": Action.GRAB})
            winners.add("a" if p["a"].grabbed_gold else "b")
        self.assertEqual(winners, {"a", "b"})

    def test_gold_in_different_cells_is_awarded_to_both(self):
        w = make_world(gold=[(1, 0), (0, 1)], agents=["a", "b"])
        w.agents["b"].direction = Direction.NORTH
        w.step({"a": MOVE, "b": MOVE})
        percepts = w.step({"a": Action.GRAB, "b": Action.GRAB})
        self.assertTrue(percepts["a"].grabbed_gold)
        self.assertTrue(percepts["b"].grabbed_gold)
        self.assertEqual(w.gold, set())

    def test_grab_after_gold_was_taken_fails(self):
        w = make_world(gold=[(0, 0)], agents=["a", "b"])
        w.step({"a": Action.GRAB, "b": Action.NO_OP})
        percepts = w.step({"b": Action.GRAB})
        self.assertFalse(percepts["b"].grabbed_gold)


class ClimbAndScoringTests(unittest.TestCase):
    def test_climb_with_gold_scores_bonus(self):
        w = make_world(gold=[(0, 0)], agents=["a"])
        w.step({"a": Action.GRAB})
        w.step({"a": Action.CLIMB})
        self.assertTrue(w.agents["a"].escaped)
        self.assertEqual(w.agents["a"].score, -1 - 1 + 1000)

    def test_climb_without_gold_only_costs_one(self):
        w = make_world(agents=["a"])
        w.step({"a": Action.CLIMB})
        self.assertTrue(w.agents["a"].escaped)
        self.assertEqual(w.agents["a"].score, -1)

    def test_bonus_scales_with_gold_count(self):
        w = make_world(width=3, height=1, gold=[(1, 0), (2, 0)], agents=["a"])
        plan = [
            MOVE, Action.GRAB, MOVE, Action.GRAB,
            Action.TURN_LEFT, Action.TURN_LEFT, MOVE, MOVE, Action.CLIMB,
        ]  # fmt: skip
        for action in plan:
            w.step({"a": action})
        self.assertEqual(w.agents["a"].gold_count, 2)
        self.assertTrue(w.agents["a"].escaped)
        self.assertEqual(w.agents["a"].score, 2000 - len(plan))

    def test_climb_outside_start_cell_has_no_effect(self):
        w = make_world(agents=["a"])
        w.step({"a": MOVE})
        w.step({"a": Action.CLIMB})
        self.assertFalse(w.agents["a"].escaped)
        self.assertEqual(w.agents["a"].score, -2)

    def test_escaped_agent_actions_are_ignored(self):
        w = make_world(agents=["a"])
        w.step({"a": Action.CLIMB})
        w.step({"a": MOVE})
        self.assertEqual(w.agents["a"].position, (0, 0))
        self.assertEqual(w.agents["a"].score, -1)

    def test_scores_are_tracked_per_agent(self):
        w = make_world(pits=[(1, 0)], agents=["a", "b"])
        w.step({"a": MOVE, "b": Action.TURN_LEFT})
        self.assertEqual(w.agents["a"].score, -1001)
        self.assertEqual(w.agents["b"].score, -1)


class MultiAgentTerminationTests(unittest.TestCase):
    def test_not_done_while_one_agent_is_still_active(self):
        w = make_world(pits=[(1, 0)], agents=["a", "b"])
        w.step({"a": MOVE, "b": Action.NO_OP})  # a dies
        self.assertFalse(w.agents["a"].alive)
        self.assertFalse(w.is_done())

    def test_done_when_all_agents_died(self):
        w = make_world(pits=[(1, 0)], agents=["a", "b"])
        w.step({"a": MOVE, "b": MOVE})
        self.assertTrue(w.is_done())

    def test_done_when_all_agents_escaped(self):
        w = make_world(agents=["a", "b"])
        w.step({"a": Action.CLIMB, "b": Action.NO_OP})
        self.assertFalse(w.is_done())
        w.step({"b": Action.CLIMB})
        self.assertTrue(w.is_done())

    def test_done_with_mix_of_dead_and_escaped(self):
        w = make_world(pits=[(1, 0)], agents=["a", "b"])
        w.step({"a": MOVE, "b": Action.CLIMB})
        self.assertTrue(w.agents["a"].alive is False and w.agents["b"].escaped)
        self.assertTrue(w.is_done())

    def test_survivor_keeps_playing_after_teammate_death(self):
        w = make_world(pits=[(1, 0)], gold=[(0, 0)], agents=["a", "b"])
        w.step({"a": MOVE, "b": Action.GRAB})
        self.assertTrue(w.agents["b"].has_gold)
        w.step({"b": Action.CLIMB})
        self.assertTrue(w.agents["b"].escaped)
        self.assertEqual(w.agents["b"].score, -2 + 1000)
        self.assertTrue(w.is_done())

    def test_step_limit_ends_episode(self):
        w = make_world(width=2, height=1, agents=["a"])
        self.assertEqual(w.max_steps, 20)
        for _ in range(w.max_steps - 1):
            w.step({"a": Action.NO_OP})
            self.assertFalse(w.is_done())
        w.step({"a": Action.NO_OP})
        self.assertTrue(w.is_done())

    def test_death_of_one_agent_does_not_affect_others_percepts(self):
        w = make_world(pits=[(1, 0), (3, 3)], agents=["a", "b"])
        percepts = w.step({"a": MOVE, "b": Action.NO_OP})
        self.assertEqual(percepts["a"], Percept())  # dead
        self.assertTrue(percepts["b"].breeze)


if __name__ == "__main__":
    unittest.main()
