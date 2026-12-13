import unittest
from src.environment.models import Action, Direction, Percept
from src.environment.world import WumpusWorld
from src.agents.single_agent import LogicalSingleAgent


class EnvironmentConcurrencyAndValidationTests(unittest.TestCase):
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
        ]
        for kwargs in invalid_configs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    WumpusWorld(**kwargs)

    def test_boundary_valid_world_configs_succeed(self):
        world = WumpusWorld(
            width=1, height=1, pit_prob=0.0, num_wumpuses=0, num_gold=0, seed=1
        )
        self.assertEqual(world.width, 1)
        self.assertEqual(world.height, 1)

        world_full_pits = WumpusWorld(
            width=3, height=3, pit_prob=1.0, num_wumpuses=0, num_gold=0, seed=1
        )
        self.assertEqual(len(world_full_pits.pits), 8)  # All cells except (0, 0)

    def test_individual_shot_feedback_with_global_scream(self):
        world = WumpusWorld(
            width=4, height=4, pit_prob=0.0, num_wumpuses=0, num_gold=0, seed=42
        )
        world.wumpuses = {(2, 0)}
        world.register_agent("a1", direction=Direction.EAST)
        world.register_agent("a2", direction=Direction.NORTH)

        percepts = world.step({"a1": Action.SHOOT, "a2": Action.SHOOT})

        self.assertTrue(percepts["a1"].hit_wumpus)
        self.assertTrue(percepts["a1"].scream)
        self.assertFalse(percepts["a2"].hit_wumpus)
        self.assertTrue(percepts["a2"].scream)

    def test_agent_perceive_distinguishes_wounded_hit_and_other_agents_kill(self):
        # Case 1: Agent hits a >1 HP Wumpus (hit_wumpus=True, scream=False)
        # -> shot_path must NOT be marked safe (no_wumpus) and stench stays.
        agent1 = LogicalSingleAgent("a1", world_width=4, world_height=4, target_gold=1)
        agent1.stench_positions.add((0, 0))
        agent1.shot_path = [(1, 0), (2, 0)]
        agent1.last_action = Action.SHOOT
        agent1.perceive(Percept(stench=True, hit_wumpus=True, scream=False))

        self.assertNotIn((1, 0), agent1.no_wumpus)
        self.assertNotIn((2, 0), agent1.no_wumpus)
        self.assertIn((0, 0), agent1.stench_positions)

        # Case 2: Agent misses, while another agent kills a Wumpus elsewhere
        # (hit_wumpus=False, scream=True) -> shooter's own shot_path IS safe.
        agent2 = LogicalSingleAgent("a2", world_width=4, world_height=4, target_gold=1)
        agent2.shot_path = [(0, 1), (0, 2)]
        agent2.last_action = Action.SHOOT
        agent2.perceive(Percept(stench=False, hit_wumpus=False, scream=True))

        self.assertIn((0, 1), agent2.no_wumpus)
        self.assertIn((0, 2), agent2.no_wumpus)

    def test_simultaneous_gold_grab_is_independent_of_dict_order(self):
        def run_grab(action_order):
            world = WumpusWorld(
                width=4, height=4, pit_prob=0.0, num_wumpuses=0, num_gold=0, seed=7
            )
            world.gold = {(0, 0)}
            world.register_agent("agent_a")
            world.register_agent("agent_b")
            percepts = world.step(action_order)
            return (
                percepts["agent_a"].grabbed_gold,
                percepts["agent_b"].grabbed_gold,
            )

        res1 = run_grab({"agent_a": Action.GRAB, "agent_b": Action.GRAB})
        res2 = run_grab({"agent_b": Action.GRAB, "agent_a": Action.GRAB})

        self.assertEqual(res1, res2)
        self.assertEqual(sum(res1), 1)  # Exactly one agent gets the gold


if __name__ == "__main__":
    unittest.main()
