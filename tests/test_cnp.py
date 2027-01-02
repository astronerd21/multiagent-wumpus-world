import unittest

from src.communication.cnp import (
    AwardResult,
    Bid,
    DEFAULT_BID_WINDOW,
    DEFAULT_TASK_TTL,
    TaskOutcome,
    TaskStatus,
    TaskType,
    apply_cancel,
    apply_done,
    create_task,
    deduplicate_cfps,
    expire_assigned_slots,
    make_accept_message,
    make_bid_message,
    make_cancel_message,
    make_cfp_message,
    make_done_message,
    make_reject_message,
    make_task_id,
    record_bid,
    reopen_bidding,
    select_winners,
)
from src.communication.message_bus import Message, MessageBus, MessageType
from src.environment.models import Action, AgentState, Percept, Direction
from src.agents.cnp_agent import CNPMultiAgent
from src.agents.multi_agent import LogicalMultiAgent
from src.environment.world import WumpusWorld


def explore_task(manager="m1", cell=(1, 2), step=0, **kwargs):
    return create_task(manager, TaskType.EXPLORE, cell, step, **kwargs)


def hunt_task(manager="m1", cell=(3, 4), step=0, **kwargs):
    return create_task(manager, TaskType.HUNT_WUMPUS, cell, step, **kwargs)


def make_bid(task, bidder, cost):
    return Bid(task_id=task.task_id, bidder_id=bidder, cost=cost)


def assign(task, *contractors, expires_at=10):
    for contractor in contractors:
        task.assigned_slots[contractor] = expires_at
    task.sync_status()


class BidTests(unittest.TestCase):
    def test_accepts_non_negative_cost(self):
        for cost in (0, 0.0, 3.5):
            with self.subTest(cost=cost):
                self.assertEqual(Bid("t", "a", cost).cost, cost)

    def test_rejects_negative_cost(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            Bid("t", "a", -0.1)

    def test_is_immutable(self):
        bid = Bid("t", "a", 1.0)
        with self.assertRaises(AttributeError):
            bid.cost = 2.0


class CNPTaskTests(unittest.TestCase):
    def test_key_is_type_and_cell(self):
        self.assertEqual(hunt_task(cell=(5, 6)).key, (TaskType.HUNT_WUMPUS, (5, 6)))

    def test_open_slots_counts_free_slots_and_bounds(self):
        task = hunt_task()
        self.assertEqual(task.open_slots, 2)
        assign(task, "a")
        self.assertEqual(task.open_slots, 1)

        task.status = TaskStatus.CLOSED
        self.assertEqual(task.open_slots, 0)

        explore = explore_task()
        explore.assigned_slots = {"a": 10, "b": 10}
        self.assertEqual(explore.open_slots, 0)

    def test_sync_status_follows_assignment(self):
        cases = (
            ([], TaskStatus.OPEN),
            (["a"], TaskStatus.OPEN),
            (["a", "b"], TaskStatus.ACTIVE),
        )
        for assigned, expected in cases:
            with self.subTest(assigned=assigned):
                task = hunt_task()
                assign(task, *assigned)
                self.assertEqual(task.status, expected)

    def test_sync_status_closes_without_needed_slots_and_stays_closed(self):
        for slots in (0, -1):
            with self.subTest(slots=slots):
                task = hunt_task()
                task.slots_needed = slots
                task.sync_status()
                self.assertEqual(task.status, TaskStatus.CLOSED)

        closed_task = hunt_task()
        closed_task.status = TaskStatus.CLOSED
        closed_task.sync_status()
        self.assertEqual(closed_task.status, TaskStatus.CLOSED)

    def test_tasks_do_not_share_mutable_defaults(self):
        first, second = explore_task(), explore_task()
        first.assigned_slots["a"] = 1
        first.bids["b"] = make_bid(first, "b", 1)
        self.assertEqual(second.assigned_slots, {})
        self.assertEqual(second.bids, {})


class CreateTaskTests(unittest.TestCase):
    def test_make_task_id_format(self):
        self.assertEqual(
            make_task_id("m1", TaskType.HUNT_WUMPUS, (3, 4), 7),
            "hunt_wumpus:3,4:m1:7",
        )

    def test_defaults_and_custom_arguments(self):
        task = explore_task(step=5)
        self.assertEqual(task.task_id, "explore:1,2:m1:5")
        self.assertEqual(task.manager_id, "m1")
        self.assertEqual(task.target_cell, (1, 2))
        self.assertEqual(task.created_step, 5)
        self.assertEqual(task.bid_deadline_step, 5 + DEFAULT_BID_WINDOW)
        self.assertEqual(task.status, TaskStatus.OPEN)

        custom = explore_task(step=3, task_id="custom", bid_window=4)
        self.assertEqual(custom.task_id, "custom")
        self.assertEqual(custom.bid_deadline_step, 7)

    def test_slots_depend_on_task_type_and_wumpus_hp(self):
        for hp in (1, 2, 5):
            with self.subTest(hp=hp):
                self.assertEqual(explore_task(wumpus_hp=hp).slots_needed, 1)
                self.assertEqual(hunt_task(wumpus_hp=hp).slots_needed, hp)

    def test_rejects_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "wumpus_hp"):
            hunt_task(wumpus_hp=0)
        with self.assertRaisesRegex(ValueError, "bid_window"):
            hunt_task(bid_window=0)


class DeduplicateCfpsTests(unittest.TestCase):
    def test_empty_and_closed_tasks(self):
        self.assertEqual(deduplicate_cfps([]), {})
        closed = explore_task()
        closed.status = TaskStatus.CLOSED
        self.assertEqual(deduplicate_cfps([closed]), {})

    def test_active_beats_open_regardless_of_order(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                open_task = explore_task(manager="a")
                active_task = explore_task(manager="z")
                assign(active_task, "worker")
                tasks = [open_task, active_task]
                if reverse:
                    tasks.reverse()
                self.assertIs(deduplicate_cfps(tasks)[open_task.key], active_task)

    def test_lower_manager_id_and_task_id_break_ties_regardless_of_order(self):
        for reverse in (False, True):
            with self.subTest(check="manager_id", reverse=reverse):
                first = explore_task(manager="a")
                second = explore_task(manager="b")
                tasks = [first, second]
                if reverse:
                    tasks.reverse()
                self.assertIs(deduplicate_cfps(tasks)[first.key], first)

            with self.subTest(check="task_id", reverse=reverse):
                first = explore_task(task_id="1")
                second = explore_task(task_id="2")
                tasks = [first, second]
                if reverse:
                    tasks.reverse()
                self.assertIs(deduplicate_cfps(tasks)[first.key], first)

    def test_result_is_sorted_and_keeps_distinct_task_types(self):
        hunt = hunt_task(cell=(0, 0))
        hunt_same_cell = hunt_task(cell=(2, 0))
        explore_a = explore_task(cell=(2, 0))
        explore_b = explore_task(cell=(1, 9))

        dedup = deduplicate_cfps([hunt, hunt_same_cell, explore_a, explore_b])
        self.assertEqual(
            list(dedup),
            [
                (TaskType.EXPLORE, (1, 9)),
                (TaskType.EXPLORE, (2, 0)),
                (TaskType.HUNT_WUMPUS, (0, 0)),
                (TaskType.HUNT_WUMPUS, (2, 0)),
            ],
        )


class RecordBidTests(unittest.TestCase):
    def test_keeps_cheapest_bid_per_bidder(self):
        task = explore_task()
        first = make_bid(task, "a", 3)
        self.assertTrue(record_bid(task, first))
        self.assertEqual(task.bids, {"a": first})

        self.assertTrue(record_bid(task, make_bid(task, "a", 1)))
        self.assertEqual(task.bids["a"].cost, 1)

        self.assertTrue(record_bid(task, make_bid(task, "a", 5)))
        self.assertEqual(task.bids["a"].cost, 1)

    def test_rejects_non_open_wrong_task_or_assigned_bidder(self):
        for status in (TaskStatus.ACTIVE, TaskStatus.CLOSED):
            with self.subTest(status=status):
                task = explore_task()
                task.status = status
                self.assertFalse(record_bid(task, make_bid(task, "a", 1)))
                self.assertEqual(task.bids, {})

        task = hunt_task()
        self.assertFalse(record_bid(task, Bid("other", "a", 1)))
        assign(task, "a")
        self.assertFalse(record_bid(task, make_bid(task, "a", 1)))
        self.assertEqual(task.bids, {})

    def test_deadline_is_inclusive_and_optional(self):
        task = explore_task(step=0, bid_window=2)
        for step, expected in ((1, True), (2, True), (3, False)):
            with self.subTest(step=step):
                self.assertIs(
                    record_bid(task, make_bid(task, "a", 1), current_step=step),
                    expected,
                )

        unbounded = explore_task()
        unbounded.bid_deadline_step = -1
        self.assertTrue(record_bid(unbounded, make_bid(unbounded, "a", 1)))


class SelectWinnersAndReopenTests(unittest.TestCase):
    def test_orders_deterministically_by_cost_and_bidder_id(self):
        task_a = explore_task()
        task_b = explore_task()

        for bidder, cost in (("a4", 5), ("a2", 5), ("a3", 3)):
            record_bid(task_a, make_bid(task_a, bidder, cost), current_step=2)
        for bidder, cost in (("a3", 3), ("a4", 5), ("a2", 5)):
            record_bid(task_b, make_bid(task_b, bidder, cost), current_step=2)

        res_a = select_winners(task_a, current_step=2)
        res_b = select_winners(task_b, current_step=2)

        self.assertEqual([b.bidder_id for b in res_a.accepted], ["a3"])
        self.assertEqual([b.bidder_id for b in res_a.rejected], ["a2", "a4"])
        self.assertEqual(res_a, res_b)
        self.assertEqual(task_a.assigned_slots, {"a3": 2 + DEFAULT_TASK_TTL})
        self.assertEqual(task_a.status, TaskStatus.ACTIVE)
        self.assertEqual(task_a.bids, {})

    def test_hunt_awards_up_to_two_distinct_contractors_and_custom_ttl(self):
        task = hunt_task()
        for bidder, cost in (("a2", 6), ("a4", 4), ("a3", 4), ("a3", 2)):
            record_bid(task, make_bid(task, bidder, cost), current_step=1)

        result = select_winners(task, current_step=2, task_ttl=5)
        self.assertEqual([b.bidder_id for b in result.accepted], ["a3", "a4"])
        self.assertEqual([b.cost for b in result.accepted], [2, 4])
        self.assertEqual([b.bidder_id for b in result.rejected], ["a2"])
        self.assertEqual(task.assigned_slots, {"a3": 7, "a4": 7})
        self.assertEqual(task.open_slots, 0)
        self.assertEqual(task.status, TaskStatus.ACTIVE)

    def test_partial_fill_no_bids_and_edge_states(self):
        partial = hunt_task()
        record_bid(partial, make_bid(partial, "a", 1))
        select_winners(partial, current_step=0)
        self.assertEqual(partial.status, TaskStatus.OPEN)
        self.assertEqual(partial.open_slots, 1)

        empty = explore_task()
        self.assertEqual(select_winners(empty, current_step=0), AwardResult([], []))
        self.assertEqual(empty.status, TaskStatus.OPEN)

        dup = hunt_task()
        assign(dup, "a", expires_at=7)
        dup.bids["a"] = make_bid(dup, "a", 0)
        self.assertEqual(select_winners(dup, current_step=1), AwardResult([], []))
        self.assertEqual(dup.assigned_slots, {"a": 7})

        full = explore_task()
        assign(full, "a")
        late = make_bid(full, "b", 1)
        full.bids["b"] = late
        self.assertEqual(select_winners(full, current_step=1), AwardResult([], [late]))

        closed = explore_task()
        closed.bids["a"] = make_bid(closed, "a", 1)
        closed.status = TaskStatus.CLOSED
        self.assertEqual(select_winners(closed, current_step=0), AwardResult([], []))
        self.assertEqual(closed.bids, {})

    def test_rejects_invalid_ttl(self):
        with self.assertRaisesRegex(ValueError, "task_ttl"):
            select_winners(explore_task(), current_step=0, task_ttl=0)

    def test_reopen_bidding_behavior_and_validation(self):
        task = hunt_task()
        task.bids["a"] = make_bid(task, "a", 1)
        self.assertTrue(reopen_bidding(task, current_step=10, bid_window=3))
        self.assertEqual(task.bid_deadline_step, 13)
        self.assertEqual(task.bids, {})
        self.assertEqual(task.status, TaskStatus.OPEN)

        default_task = explore_task()
        self.assertTrue(reopen_bidding(default_task, current_step=10))
        self.assertEqual(default_task.bid_deadline_step, 10 + DEFAULT_BID_WINDOW)

        for closed in (True, False):
            with self.subTest(closed=closed):
                blocked = explore_task()
                if closed:
                    blocked.status = TaskStatus.CLOSED
                else:
                    assign(blocked, "a")
                prev = (blocked.status, blocked.bid_deadline_step)
                self.assertFalse(reopen_bidding(blocked, current_step=10))
                self.assertEqual((blocked.status, blocked.bid_deadline_step), prev)

        with self.assertRaisesRegex(ValueError, "bid_window"):
            reopen_bidding(explore_task(), current_step=0, bid_window=0)


class DoneCancelAndExpiryTests(unittest.TestCase):
    def test_nonlethal_hit_single_contractor_decrements_until_closed(self):
        task = hunt_task(step=0)
        record_bid(task, make_bid(task, "a2", 3), current_step=2)
        select_winners(task, current_step=2, task_ttl=5)

        self.assertTrue(apply_done(task, "a2", TaskOutcome.HIT_NONLETHAL))
        self.assertEqual(task.slots_needed, 1)
        self.assertEqual(task.assigned_slots, {})
        self.assertEqual(task.open_slots, 1)
        self.assertEqual(task.status, TaskStatus.OPEN)

        self.assertTrue(reopen_bidding(task, current_step=4))
        record_bid(task, make_bid(task, "a3", 4), current_step=6)
        select_winners(task, current_step=6, task_ttl=5)
        task.bids["a4"] = make_bid(task, "a4", 9)

        self.assertTrue(apply_done(task, "a3", "hit_nonlethal"))
        self.assertEqual(task.slots_needed, 0)
        self.assertEqual(task.assigned_slots, {})
        self.assertEqual(task.bids, {})
        self.assertEqual(task.status, TaskStatus.CLOSED)

    def test_nonlethal_hit_two_contractors_ignores_duplicate_and_stranger(self):
        task = hunt_task()
        assign(task, "a2", "a3", expires_at=7)

        self.assertFalse(apply_done(task, "x", TaskOutcome.HIT_NONLETHAL))
        self.assertTrue(apply_done(task, "a2", TaskOutcome.HIT_NONLETHAL))
        self.assertEqual(task.slots_needed, 1)
        self.assertEqual(task.assigned_slots, {"a3": 7})
        self.assertEqual(task.open_slots, 0)
        self.assertEqual(task.status, TaskStatus.ACTIVE)

        self.assertFalse(apply_done(task, "a2", TaskOutcome.HIT_NONLETHAL))
        self.assertEqual(task.slots_needed, 1)
        self.assertEqual(task.assigned_slots, {"a3": 7})

    def test_nonlethal_hit_on_last_slot_closes(self):
        task = hunt_task(wumpus_hp=1)
        assign(task, "a")
        task.bids["b"] = make_bid(task, "b", 1)
        self.assertTrue(apply_done(task, "a", TaskOutcome.HIT_NONLETHAL))
        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertEqual(task.assigned_slots, {})
        self.assertEqual(task.bids, {})

    def test_terminal_outcomes_close_task_including_from_unassigned_agent(self):
        for outcome in (
            TaskOutcome.EXPLORED,
            TaskOutcome.KILLED,
            TaskOutcome.STALE_CLEARED,
        ):
            with self.subTest(outcome=outcome):
                task = hunt_task()
                assign(task, "a")
                task.bids["b"] = make_bid(task, "b", 1)

                self.assertTrue(apply_done(task, "a", outcome))
                self.assertEqual(task.status, TaskStatus.CLOSED)
                self.assertEqual(task.slots_needed, 0)
                self.assertEqual(task.assigned_slots, {})
                self.assertEqual(task.bids, {})
                self.assertFalse(apply_done(task, "a", outcome))
                self.assertFalse(apply_cancel(task, "a"))
                self.assertFalse(reopen_bidding(task, current_step=3))

        stranger_task = hunt_task()
        assign(stranger_task, "a")
        self.assertTrue(apply_done(stranger_task, "x", TaskOutcome.KILLED))
        self.assertEqual(stranger_task.status, TaskStatus.CLOSED)

    def test_apply_done_accepts_string_and_rejects_unknown_outcome(self):
        task = explore_task()
        self.assertTrue(apply_done(task, "a", "explored"))
        with self.assertRaises(ValueError):
            apply_done(explore_task(), "a", "unknown")

    def test_apply_cancel_releases_slot_and_guards_state(self):
        task = hunt_task()
        assign(task, "a2", "a3", expires_at=12)

        self.assertFalse(apply_cancel(task, "x"))
        self.assertTrue(apply_cancel(task, "a2"))
        self.assertFalse(apply_cancel(task, "a2"))
        self.assertEqual(task.assigned_slots, {"a3": 12})
        self.assertEqual(task.open_slots, 1)
        self.assertEqual(task.status, TaskStatus.OPEN)

        closed = explore_task()
        closed.status = TaskStatus.CLOSED
        closed.assigned_slots["a"] = 10
        self.assertFalse(apply_cancel(closed, "a"))

    def test_expire_assigned_slots_boundary_sorted_and_closed(self):
        for step, expected in ((9, []), (10, ["a"]), (11, ["a"])):
            with self.subTest(step=step):
                task = explore_task()
                assign(task, "a", expires_at=10)
                self.assertEqual(expire_assigned_slots(task, step), expected)

        multi = hunt_task(wumpus_hp=3)
        multi.assigned_slots = {"c": 5, "b": 20, "a": 4}
        multi.sync_status()
        self.assertEqual(expire_assigned_slots(multi, 10), ["a", "c"])
        self.assertEqual(multi.assigned_slots, {"b": 20})
        self.assertEqual(multi.status, TaskStatus.OPEN)

        closed = explore_task()
        closed.status = TaskStatus.CLOSED
        closed.assigned_slots["a"] = 0
        self.assertEqual(expire_assigned_slots(closed, 10), [])


class MessageAndBusIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.bus = MessageBus()
        self.agents = {
            agent_id: AgentState(agent_id=agent_id)
            for agent_id in ("a1", "a2", "a3", "a4")
        }

    def assert_message(self, msg, *, sender, msg_type, recipient, step, payload):
        self.assertEqual(msg.sender_id, sender)
        self.assertEqual(msg.msg_type, msg_type)
        self.assertEqual(msg.recipient_id, recipient)
        self.assertEqual(msg.step, step)
        self.assertEqual(msg.payload, payload)

    def test_message_builders(self):
        task = hunt_task(step=2)
        self.assert_message(
            make_cfp_message(task, step=3),
            sender="m1",
            msg_type=MessageType.CFP,
            recipient=None,
            step=3,
            payload={
                "task_id": task.task_id,
                "manager_id": "m1",
                "task_type": TaskType.HUNT_WUMPUS,
                "target_cell": (3, 4),
                "slots_needed": 2,
                "created_step": 2,
                "bid_deadline_step": 4,
            },
        )
        self.assert_message(
            make_bid_message("t", "a", "m", 2.5, step=1),
            sender="a",
            msg_type=MessageType.BID,
            recipient="m",
            step=1,
            payload={"task_id": "t", "bidder_id": "a", "cost": 2.5},
        )
        self.assert_message(
            make_accept_message("t", "m", "a", expires_at_step=20, step=5),
            sender="m",
            msg_type=MessageType.ACCEPT,
            recipient="a",
            step=5,
            payload={
                "task_id": "t",
                "manager_id": "m",
                "contractor_id": "a",
                "expires_at_step": 20,
            },
        )
        self.assert_message(
            make_reject_message("t", "m", "a", step=5),
            sender="m",
            msg_type=MessageType.REJECT,
            recipient="a",
            step=5,
            payload={"task_id": "t", "manager_id": "m", "bidder_id": "a"},
        )

        done_msg = make_done_message("t", "a", "m", "killed", step=8)
        self.assert_message(
            done_msg,
            sender="a",
            msg_type=MessageType.DONE,
            recipient="m",
            step=8,
            payload={
                "task_id": "t",
                "contractor_id": "a",
                "outcome": TaskOutcome.KILLED,
            },
        )
        self.assertIsInstance(done_msg.payload["outcome"], TaskOutcome)
        with self.assertRaises(ValueError):
            make_done_message("t", "a", "m", "unknown", step=0)

        self.assert_message(
            make_cancel_message("t", "a", "m", "blocked", step=9),
            sender="a",
            msg_type=MessageType.CANCEL,
            recipient="m",
            step=9,
            payload={
                "task_id": "t",
                "contractor_id": "a",
                "reason": "blocked",
            },
        )

    def test_cnp_messages_use_message_bus_delay_and_count(self):
        task = create_task("a1", TaskType.EXPLORE, (1, 0), created_step=1)
        cfp = make_cfp_message(task, step=1)
        self.bus.send(cfp)

        inboxes_step_1 = self.bus.deliver(self.agents, step=1)
        for agent_id in self.agents:
            self.assertEqual(inboxes_step_1[agent_id], [])

        inboxes_step_2 = self.bus.deliver(self.agents, step=2)
        self.assertEqual(inboxes_step_2["a1"], [])
        self.assertEqual(inboxes_step_2["a2"], [cfp])
        self.assertEqual(inboxes_step_2["a3"], [cfp])
        self.assertEqual(inboxes_step_2["a4"], [cfp])

        bid = make_bid_message(task.task_id, "a2", "a1", cost=2, step=2)
        self.bus.send(bid)
        self.assertEqual(self.bus.deliver(self.agents, step=2)["a1"], [])

        inboxes_step_3 = self.bus.deliver(self.agents, step=3)
        self.assertEqual(inboxes_step_3["a1"], [bid])
        self.assertEqual(inboxes_step_3["a2"], [])
        self.assertEqual(inboxes_step_3["a3"], [])
        self.assertEqual(inboxes_step_3["a4"], [])

        accept = make_accept_message(
            task.task_id, "a1", "a2", expires_at_step=18, step=3
        )
        reject = make_reject_message(task.task_id, "a1", "a3", step=3)
        done = make_done_message(task.task_id, "a2", "a1", "explored", step=3)
        cancel = make_cancel_message(task.task_id, "a4", "a1", "blocked", step=3)
        for msg in (accept, reject, done, cancel):
            self.bus.send(msg)

        inboxes_step_4 = self.bus.deliver(self.agents, step=4)
        self.assertEqual(inboxes_step_4["a1"], [done, cancel])
        self.assertEqual(inboxes_step_4["a2"], [accept])
        self.assertEqual(inboxes_step_4["a3"], [reject])
        self.assertEqual(inboxes_step_4["a4"], [])
        self.assertEqual(done.payload["outcome"], "explored")
        self.assertEqual(self.bus.message_count, 6)

    def test_hunt_lifecycle(self):
        task = hunt_task(step=0)
        self.assertTrue(record_bid(task, make_bid(task, "a", 1), current_step=1))
        self.assertTrue(record_bid(task, make_bid(task, "b", 2), current_step=2))
        select_winners(task, current_step=2)
        self.assertEqual(task.status, TaskStatus.ACTIVE)

        self.assertTrue(apply_cancel(task, "b"))
        self.assertTrue(reopen_bidding(task, current_step=5))
        self.assertTrue(record_bid(task, make_bid(task, "c", 4), current_step=6))
        select_winners(task, current_step=7)
        self.assertEqual(task.status, TaskStatus.ACTIVE)

        self.assertTrue(apply_done(task, "a", TaskOutcome.HIT_NONLETHAL))
        self.assertEqual(task.slots_needed, 1)
        self.assertEqual(list(task.assigned_slots), ["c"])
        self.assertEqual(task.status, TaskStatus.ACTIVE)

        self.assertTrue(apply_done(task, "c", TaskOutcome.KILLED))
        self.assertEqual(task.status, TaskStatus.CLOSED)


class CNPMultiAgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = CNPMultiAgent(
            agent_id="a1",
            world_width=4,
            world_height=4,
            target_gold=1,
            allow_arrow_resupply=True,
        )

    def test_announces_safe_exploration_tasks(self):
        self.agent.perceive(Percept())
        messages = self.agent.drain_outbox(step=0)
        targets = set()

        for message in messages:
            if message.msg_type == MessageType.CFP:
                self.assertEqual(message.payload["task_type"], TaskType.EXPLORE)
                self.assertEqual(message.step, 0)
                targets.add(message.payload["target_cell"])

        self.assertEqual(targets, {(1, 0), (0, 1)})

    def test_async_task_negotiation(self):
        contractor = CNPMultiAgent(
            agent_id="a2",
            world_width=4,
            world_height=4,
            target_gold=1,
        )

        bus = MessageBus()
        agents = {
            "a1": AgentState(agent_id="a1"),
            "a2": AgentState(agent_id="a2"),
        }
        self.agent.perceive(Percept())
        contractor.perceive(Percept())

        # CFP
        for message in self.agent.drain_outbox(step=0):
            bus.send(message)

        self.assertEqual(bus.deliver(agents, step=0)["a2"], [])

        # BID
        contractor.receive_messages(bus.deliver(agents, step=1)["a2"])
        for message in contractor.drain_outbox(step=1):
            bus.send(message)

        self.assertIsNotNone(contractor.pending_bid)
        self.assertIsNone(contractor.active_task)

        # ACCEPT
        self.agent.receive_messages(bus.deliver(agents, step=2)["a1"])
        for message in self.agent.drain_outbox(step=2):
            bus.send(message)

        # Activate the task
        contractor.receive_messages(bus.deliver(agents, step=3)["a2"])
        contractor.drain_outbox(step=3)
        self.assertIsNone(contractor.pending_bid)
        self.assertIsNotNone(contractor.active_task)

    def test_only_one_pending_bid(self):
        self.agent.perceive(Percept())
        first = explore_task(manager="m1", cell=(1, 0), step=0)
        second = explore_task(manager="m2", cell=(0, 1), step=0)
        self.agent.receive_messages(
            [
                make_cfp_message(first, step=0),
                make_cfp_message(second, step=0),
            ]
        )

        messages = self.agent.drain_outbox(step=1)

        bids = []

        for message in messages:
            if message.msg_type == MessageType.BID:
                bids.append(message)

        self.assertEqual(len(bids), 1)
        self.assertIsNotNone(self.agent.pending_bid)
        self.assertIsNone(self.agent.active_task)

        messages = self.agent.drain_outbox(step=2)
        for message in messages:
            self.assertNotEqual(message.msg_type, MessageType.BID)

    def test_multiple_accepts_keep_only_first_task(self):
        first = explore_task(manager="m1", cell=(1, 0), step=0)
        second = explore_task(manager="m2", cell=(0, 1), step=0)
        self.agent.tasks[first.task_id] = first
        self.agent.tasks[second.task_id] = second
        self.agent.pending_bid = first
        self.agent.receive_messages(
            [
                make_accept_message(first.task_id, "m1", "a1", 10, step=2),
                make_accept_message(second.task_id, "m2", "a1", 10, step=2),
            ]
        )

        messages = self.agent.drain_outbox(step=3)

        self.assertEqual(self.agent.active_task.task_id, first.task_id)
        self.assertIsNone(self.agent.pending_bid)

        cancellations = []

        for message in messages:
            if message.msg_type == MessageType.CANCEL:
                cancellations.append(message)

        self.assertEqual(len(cancellations), 1)
        self.assertEqual(cancellations[0].payload["task_id"], second.task_id)
        self.assertEqual(cancellations[0].payload["reason"], "already_busy")

    def test_accept_for_unbid_task_arrives_before_valid_accept(self):
        task_a = explore_task(manager="m1", cell=(1, 0), step=0)
        task_b = explore_task(manager="m2", cell=(0, 1), step=0)
        self.agent.tasks[task_a.task_id] = task_a
        self.agent.tasks[task_b.task_id] = task_b
        self.agent.pending_bid = task_a

        # B's accept arrives first, but A is processed first after sorting
        self.agent.receive_messages(
            [
                make_accept_message(task_b.task_id, "m2", "a1", 10, step=2),
                make_accept_message(task_a.task_id, "m1", "a1", 10, step=2),
            ]
        )
        messages = self.agent.drain_outbox(step=3)

        self.assertIs(self.agent.active_task, task_a)
        self.assertIsNone(self.agent.pending_bid)

        cancellations = [
            message for message in messages if message.msg_type == MessageType.CANCEL
        ]
        self.assertEqual(len(cancellations), 1)
        self.assertEqual(cancellations[0].recipient_id, "m2")
        self.assertEqual(cancellations[0].payload["task_id"], task_b.task_id)
        self.assertEqual(cancellations[0].payload["reason"], "already_busy")

    def test_manager_death_releases_tasks_and_pending_bid(self):
        self.agent.perceive(Percept())
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task
        self.agent.pending_bid = task
        self.agent._pending_bid_deadline = task.bid_deadline_step

        death = Message(
            sender_id="m1",
            msg_type=MessageType.AGENT_DEAD,
            payload={"pos": (3, 3)},
            step=0,
        )

        self.agent.receive_messages([death])
        messages = self.agent.drain_outbox(step=1)

        self.assertIsNone(self.agent.pending_bid)
        self.assertEqual(task.status, TaskStatus.CLOSED)

        targets = set()

        for message in messages:
            if message.msg_type == MessageType.CFP:
                targets.add(message.payload["target_cell"])

        self.assertIn((1, 0), targets)

    def test_pending_bid_expires_without_manager_response(self):
        self.agent.perceive(Percept())
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task
        self.agent.pending_bid = task
        self.agent._pending_bid_deadline = task.bid_deadline_step

        self.agent.drain_outbox(step=2)

        self.assertIsNotNone(self.agent.pending_bid)

        self.agent.drain_outbox(step=3)

        self.assertIsNone(self.agent.pending_bid)
        self.assertIsNone(self.agent._pending_bid_deadline)
        self.assertEqual(task.status, TaskStatus.CLOSED)

    def test_active_task_is_reannounced_after_manager_death(self):
        self.agent.perceive(Percept())
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")
        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task

        death = Message(
            sender_id="m1",
            msg_type=MessageType.AGENT_DEAD,
            payload={"pos": (3, 3)},
            step=1,
        )

        self.agent.receive_messages([death])
        messages = self.agent.drain_outbox(step=2)

        self.assertIsNone(self.agent.active_task)
        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertEqual(task.assigned_slots, {})

        targets = set()

        for message in messages:
            if message.msg_type == MessageType.CFP:
                targets.add(message.payload["target_cell"])

        self.assertIn((1, 0), targets)

    def test_nonlethal_hit_reduces_required_slots(self):
        self.agent.no_wumpus.add((0, 1))
        self.agent.perceive(Percept(stench=True))
        task = hunt_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")

        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task
        self.assertEqual(self.agent.choose_action(), Action.SHOOT)
        self.agent.perceive(Percept(stench=True, hit_wumpus=True, scream=False))

        messages = self.agent.drain_outbox(step=1)

        self.assertEqual(task.slots_needed, 1)
        self.assertIsNone(self.agent.active_task)
        self.assertNotEqual(task.status, TaskStatus.CLOSED)

        done = []

        for message in messages:
            if message.msg_type == MessageType.DONE:
                done.append(message)

        self.assertEqual(len(done), 1)
        self.assertEqual(done[0].payload["outcome"], TaskOutcome.HIT_NONLETHAL)

    def test_ambiguous_hit_cancels_hunting_task(self):
        self.agent.perceive(Percept(stench=True))
        task = hunt_task(manager="m1", cell=(2, 0), step=0)
        assign(task, "a1")
        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task
        self.agent.shot_path = [(1, 0), (2, 0), (3, 0)]
        self.agent.last_action = Action.SHOOT
        self.agent.perceive(Percept(stench=True, hit_wumpus=True, scream=False))

        messages = self.agent.drain_outbox(step=1)

        self.assertIsNone(self.agent.active_task)
        self.assertEqual(task.slots_needed, 2)

        cancellations = []

        for message in messages:
            self.assertNotEqual(message.msg_type, MessageType.DONE)
            if message.msg_type == MessageType.CANCEL:
                cancellations.append(message)

        self.assertEqual(len(cancellations), 1)
        self.assertEqual(cancellations[0].payload["reason"], "ambiguous_hit")

    def test_lethal_hit_closes_hunting_task(self):
        self.agent.no_wumpus.add((0, 1))
        self.agent.perceive(Percept(stench=True))
        task = hunt_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")
        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task

        self.assertEqual(self.agent.choose_action(), Action.SHOOT)

        self.agent.perceive(Percept(stench=False, hit_wumpus=True, scream=True))

        messages = self.agent.drain_outbox(step=1)

        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertEqual(task.slots_needed, 0)
        self.assertIsNone(self.agent.active_task)
        self.assertIn((1, 0), self.agent.no_wumpus)

        done = []

        for message in messages:
            if message.msg_type == MessageType.DONE:
                done.append(message)

        self.assertEqual(len(done), 1)
        self.assertEqual(done[0].payload["outcome"], TaskOutcome.KILLED)

    def test_manager_processes_hunting_results(self):
        task = hunt_task(manager="a1", cell=(1, 0), step=0)
        assign(task, "a2", "a3")
        self.agent.tasks[task.task_id] = task
        self.agent.receive_messages(
            [
                make_done_message(
                    task.task_id, "a2", "a1", TaskOutcome.HIT_NONLETHAL, step=1
                )
            ]
        )
        self.agent.drain_outbox(step=2)

        self.assertEqual(task.slots_needed, 1)
        self.assertNotIn("a2", task.assigned_slots)
        self.assertEqual(task.status, TaskStatus.ACTIVE)

        self.agent.receive_messages(
            [make_done_message(task.task_id, "a3", "a1", TaskOutcome.KILLED, step=3)]
        )
        self.agent.drain_outbox(step=4)

        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertEqual(task.slots_needed, 0)

    def test_reserved_wumpus_blocks_fallback_shot(self):
        self.agent.no_wumpus.add((0, 1))
        self.agent.perceive(Percept(stench=True))
        task = hunt_task(manager="m1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task

        self.assertIsNone(self.agent._choose_shooting_action())

        task.status = TaskStatus.CLOSED

        self.assertEqual(self.agent._choose_shooting_action(), Action.SHOOT)

    def test_bump_cancels_active_task(self):
        self.agent.perceive(Percept())
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")
        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task

        self.assertEqual(self.agent.choose_action(), Action.MOVE_FORWARD)

        self.agent.perceive(Percept(bump=True))
        messages = self.agent.drain_outbox(step=1)

        self.assertIsNone(self.agent.active_task)

        cancellations = []

        for message in messages:
            if message.msg_type == MessageType.CANCEL:
                cancellations.append(message)

        self.assertEqual(len(cancellations), 1)
        self.assertEqual(cancellations[0].payload["reason"], "bump")

    def test_grab_has_priority_over_active_task(self):
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")
        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task
        self.agent.perceive(Percept(glitter=True))

        self.assertEqual(self.agent.choose_action(), Action.GRAB)

    def test_escape_has_priority_when_gold_target_is_reached(self):
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")
        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task
        self.agent.gold_count = self.agent.target_gold
        self.agent.action_queue.append(Action.MOVE_FORWARD)

        self.assertEqual(self.agent.choose_action(), Action.CLIMB)
        self.assertIsNone(self.agent.active_task)
        self.assertEqual(len(self.agent.action_queue), 0)

        messages = self.agent.drain_outbox(1)

        cancellations = []
        for message in messages:
            if message.msg_type == MessageType.CANCEL:
                cancellations.append(message)

        self.assertEqual(len(cancellations), 1)
        self.assertEqual(cancellations[0].payload["reason"], "returning_home")

    def test_bid_cost_counts_required_actions(self):
        self.agent.perceive(Percept())
        task = explore_task(manager="m1", cell=(0, 1), step=0)
        self.agent.receive_messages([make_cfp_message(task, step=0)])
        messages = self.agent.drain_outbox(step=1)

        bids = []

        for message in messages:
            if message.msg_type == MessageType.BID:
                bids.append(message)

        self.assertEqual(len(bids), 1)
        self.assertEqual(bids[0].payload["cost"], 2)

    def test_agent_without_arrow_does_not_bid_on_hunt_task(self):
        self.agent.no_wumpus.add((0, 1))
        self.agent.perceive(Percept(stench=True))
        self.agent.has_arrow = False
        task = hunt_task(manager="m1", cell=(1, 0), step=0)

        self.agent.receive_messages([make_cfp_message(task, step=0)])
        messages = self.agent.drain_outbox(step=1)

        self.assertIsNone(self.agent.pending_bid)

        for message in messages:
            self.assertNotEqual(message.msg_type, MessageType.BID)

    def test_exploration_task_sends_done(self):
        self.agent.perceive(Percept())
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")
        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task

        self.assertEqual(self.agent.choose_action(), Action.MOVE_FORWARD)

        self.agent.perceive(Percept())
        self.assertEqual(self.agent._task_result, TaskOutcome.EXPLORED)

        messages = self.agent.drain_outbox(step=1)

        self.assertIn((1, 0), self.agent.visited)
        self.assertIsNone(self.agent.active_task)
        self.assertEqual(task.status, TaskStatus.CLOSED)

        done = []

        for message in messages:
            if message.msg_type == MessageType.DONE:
                done.append(message)

        self.assertEqual(len(done), 1)
        self.assertEqual(done[0].payload["outcome"], TaskOutcome.EXPLORED)
        self.assertEqual(done[0].step, 1)

    def test_hunt_only_without_explore_targets(self):
        self.agent.no_wumpus.add((0, 1))
        self.agent.perceive(Percept(stench=True))
        messages = self.agent.drain_outbox(0)

        task_types = {
            message.payload["task_type"]
            for message in messages
            if message.msg_type == MessageType.CFP
        }

        self.assertEqual(task_types, {TaskType.EXPLORE})

        self.agent.team_visited.add((0, 1))
        messages = self.agent.drain_outbox(1)

        task_types = {
            message.payload["task_type"]
            for message in messages
            if message.msg_type == MessageType.CFP
        }

        self.assertEqual(task_types, {TaskType.HUNT_WUMPUS})

    def test_manager_rejects_losing_bid(self):
        task = explore_task(manager="a1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task

        self.agent.receive_messages(
            [
                make_bid_message(task.task_id, "a2", "a1", 1, step=1),
                make_bid_message(task.task_id, "a3", "a1", 2, step=1),
            ]
        )

        messages = self.agent.drain_outbox(2)
        accepted = []
        rejected = []
        for message in messages:
            if message.msg_type == MessageType.ACCEPT:
                accepted.append(message.recipient_id)
            elif message.msg_type == MessageType.REJECT:
                rejected.append(message.recipient_id)

        self.assertEqual(accepted, ["a2"])
        self.assertEqual(rejected, ["a3"])

    def test_reopen_task_without_bids(self):
        task = explore_task(manager="a1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task

        messages = self.agent.drain_outbox(2)
        cfps = [message for message in messages if message.msg_type == MessageType.CFP]

        self.assertEqual(len(cfps), 1)
        self.assertEqual(cfps[0].payload["task_id"], task.task_id)
        self.assertEqual(task.bid_deadline_step, 4)
        self.assertEqual(task.status, TaskStatus.OPEN)

    def test_reopen_partially_assigned_task(self):
        task = hunt_task(manager="a1", cell=(1, 0), step=0)
        assign(task, "a2")
        self.agent.tasks[task.task_id] = task
        messages = self.agent.drain_outbox(2)

        cfps = [message for message in messages if message.msg_type == MessageType.CFP]

        self.assertEqual(len(cfps), 1)
        self.assertEqual(cfps[0].payload["task_id"], task.task_id)
        self.assertEqual(task.bid_deadline_step, 4)
        self.assertEqual(task.open_slots, 1)
        self.assertIn("a2", task.assigned_slots)

    def test_reopen_task_after_contractor_timeout(self):
        task = explore_task(manager="a1", cell=(1, 0), step=0)
        assign(task, "a2", expires_at=5)
        self.agent.tasks[task.task_id] = task

        messages = self.agent.drain_outbox(5)

        cfps = [message for message in messages if message.msg_type == MessageType.CFP]

        self.assertNotIn("a2", task.assigned_slots)
        self.assertEqual(task.status, TaskStatus.OPEN)
        self.assertEqual(len(cfps), 1)
        self.assertEqual(cfps[0].payload["task_id"], task.task_id)

    def test_reopen_task_after_nonlethal_hit(self):
        task = hunt_task(manager="a1", cell=(1, 0), step=0)
        assign(task, "a2")
        self.agent.tasks[task.task_id] = task

        self.agent.receive_messages(
            [
                make_done_message(
                    task.task_id,
                    "a2",
                    "a1",
                    TaskOutcome.HIT_NONLETHAL,
                    step=1,
                )
            ]
        )

        messages = self.agent.drain_outbox(2)

        cfps = [message for message in messages if message.msg_type == MessageType.CFP]

        self.assertEqual(task.slots_needed, 1)
        self.assertNotIn("a2", task.assigned_slots)
        self.assertEqual(len(cfps), 1)
        self.assertEqual(cfps[0].payload["slots_needed"], 1)

    def test_hunt_task_sends_stale_cleared(self):
        task = hunt_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")
        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task

        self.agent.no_wumpus.add((1, 0))
        self.agent.choose_action()
        messages = self.agent.drain_outbox(1)

        done = [message for message in messages if message.msg_type == MessageType.DONE]

        self.assertEqual(len(done), 1)
        self.assertEqual(done[0].payload["outcome"], TaskOutcome.STALE_CLEARED)
        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertIsNone(self.agent.active_task)

    def test_no_bid_when_target_gold_collected(self):
        self.agent.perceive(Percept())
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task
        self.agent.gold_count = self.agent.target_gold
        self.agent._send_bid(1)

        bids = [
            message
            for message in self.agent._cnp_outbox
            if message.msg_type == MessageType.BID
        ]

        self.assertEqual(bids, [])
        self.assertIsNone(self.agent.pending_bid)

    def test_no_bid_when_returning_for_arrow(self):
        self.agent.perceive(Percept())
        task = explore_task(manager="m1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task

        self.agent.has_arrow = False
        self.agent._returning_for_arrow = True
        self.agent._send_bid(1)

        bids = [
            message
            for message in self.agent._cnp_outbox
            if message.msg_type == MessageType.BID
        ]

        self.assertEqual(bids, [])
        self.assertIsNone(self.agent.pending_bid)

    def test_no_bid_when_active_task_exists(self):
        self.agent.perceive(Percept())
        task_a = explore_task(manager="m1", cell=(1, 0), step=0)
        task_b = explore_task(manager="m2", cell=(0, 1), step=0)

        assign(task_a, "a1")

        self.agent.tasks[task_a.task_id] = task_a
        self.agent.tasks[task_b.task_id] = task_b
        self.agent.active_task = task_a

        self.agent._send_bid(1)

        bids = [
            message
            for message in self.agent._cnp_outbox
            if message.msg_type == MessageType.BID
        ]

        self.assertEqual(bids, [])
        self.assertIsNone(self.agent.pending_bid)
        self.assertIs(self.agent.active_task, task_a)

    def test_closed_task_clears_pending_bid(self):
        task = explore_task(manager="m1", cell=(1, 0), step=0)

        self.agent.tasks[task.task_id] = task
        self.agent.pending_bid = task
        self.agent._pending_bid_deadline = task.bid_deadline_step

        self.agent.team_visited.add((1, 0))
        self.agent._close_resolved_tasks()

        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertIsNone(self.agent.pending_bid)
        self.assertIsNone(self.agent._pending_bid_deadline)

    def test_duplicate_task_clears_pending_bid(self):
        task_a = explore_task(manager="m1", cell=(1, 0), step=0)
        task_b = explore_task(manager="m2", cell=(1, 0), step=0)

        self.agent.tasks[task_a.task_id] = task_a
        self.agent.tasks[task_b.task_id] = task_b
        self.agent.pending_bid = task_b
        self.agent._pending_bid_deadline = task_b.bid_deadline_step

        self.agent._deduplicate_tasks()

        self.assertEqual(task_a.status, TaskStatus.OPEN)
        self.assertEqual(task_b.status, TaskStatus.CLOSED)
        self.assertIsNone(self.agent.pending_bid)
        self.assertIsNone(self.agent._pending_bid_deadline)

    def test_dead_contractor_cannot_bid_in_same_step(self):
        task = hunt_task(manager="a1", cell=(1, 0), step=0)
        assign(task, "a2")
        self.agent.tasks[task.task_id] = task

        self.agent.receive_messages(
            [
                make_bid_message(task.task_id, "a2", "a1", 1, step=1),
                Message(
                    sender_id="a2",
                    msg_type=MessageType.AGENT_DEAD,
                    payload={"pos": (3, 3)},
                    step=1,
                ),
            ]
        )

        messages = self.agent.drain_outbox(2)

        self.assertIn("a2", self.agent._dead_agents)
        self.assertNotIn("a2", task.assigned_slots)
        self.assertNotIn("a2", task.bids)

        for message in messages:
            if message.msg_type == MessageType.ACCEPT:
                self.assertNotEqual(message.recipient_id, "a2")

    def test_done_killed_from_dead_contractor(self):
        task = hunt_task(manager="a1", cell=(1, 0), step=0)
        assign(task, "a2")
        self.agent.tasks[task.task_id] = task

        self.agent.receive_messages(
            [
                Message(
                    sender_id="a2",
                    msg_type=MessageType.AGENT_DEAD,
                    payload={"pos": (3, 3)},
                    step=1,
                ),
                make_done_message(
                    task.task_id,
                    "a2",
                    "a1",
                    TaskOutcome.KILLED,
                    step=1,
                ),
            ]
        )

        self.agent.drain_outbox(2)

        self.assertIn("a2", self.agent._dead_agents)
        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertEqual(task.slots_needed, 0)

    def test_idle_falls_back_to_logical_multi_agent(self):
        baseline = LogicalMultiAgent(
            agent_id="a1",
            world_width=4,
            world_height=4,
            target_gold=1,
            allow_arrow_resupply=True,
        )

        self.agent.perceive(Percept())
        baseline.perceive(Percept())

        self.assertIsNone(self.agent.active_task)
        self.assertEqual(self.agent.choose_action(), baseline.choose_action())

    def test_multi_agent_run_over_message_bus(self):
        world = WumpusWorld(
            width=4,
            height=4,
            pit_prob=0.0,
            num_wumpuses=0,
            num_gold=0,
            seed=1,
            wumpus_hp=2,
            allow_arrow_resupply=True,
        )
        world.gold = {(2, 2)}

        agents = {}

        for agent_id, direction in (
            ("a1", Direction.EAST),
            ("a2", Direction.NORTH),
        ):
            world.register_agent(agent_id, direction=direction)
            agents[agent_id] = CNPMultiAgent(
                agent_id=agent_id,
                world_width=4,
                world_height=4,
                target_gold=1,
                direction=direction,
                allow_arrow_resupply=True,
            )

        bus = MessageBus()
        percepts = {aid: world.get_percept(aid) for aid in agents}

        while not world.is_done():
            inboxes = bus.deliver(world.agents, world.step_count)
            actions = {}

            for agent_id in inboxes:
                agent = agents[agent_id]
                agent.perceive(percepts[agent_id])
                agent.receive_messages(inboxes[agent_id])
                for message in agent.drain_outbox(world.step_count):
                    bus.send(message)

                actions[agent_id] = agent.choose_action()

            percepts = world.step(actions)

        self.assertLess(world.step_count, world.max_steps)
        self.assertTrue(all(state.alive for state in world.agents.values()))
        self.assertTrue(all(state.escaped for state in world.agents.values()))
        self.assertEqual(sum(state.gold_count for state in world.agents.values()), 1)
        self.assertGreater(bus.message_count, 0)

    def test_late_cfp_does_not_increase_slots(self):
        task = hunt_task(manager="m1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task

        task.slots_needed = 1

        late_task = hunt_task(manager="m1", cell=(1, 0), step=0)
        late_task.bid_deadline_step = 4

        self.agent._handle_cfp(make_cfp_message(late_task, step=2))

        self.assertEqual(task.slots_needed, 1)
        self.assertEqual(task.bid_deadline_step, 4)

    def test_late_cfp_does_not_reopen_closed_task(self):
        task = hunt_task(manager="m1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task

        apply_done(task, "a2", TaskOutcome.KILLED)

        late_task = hunt_task(manager="m1", cell=(1, 0), step=0)
        late_task.bid_deadline_step = 4

        self.agent._handle_cfp(make_cfp_message(late_task, step=2))

        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertEqual(task.slots_needed, 0)
        self.assertEqual(task.bid_deadline_step, 2)

    def test_timed_out_task_can_reopen(self):
        task = hunt_task(manager="m1", cell=(1, 0), step=0)
        self.agent.tasks[task.task_id] = task
        self.agent.pending_bid = task
        self.agent._pending_bid_deadline = task.bid_deadline_step

        self.agent._expire_tasks(3)

        self.assertEqual(task.status, TaskStatus.CLOSED)
        self.assertIn(task.task_id, self.agent._timed_out_tasks)

        new_task = hunt_task(manager="m1", cell=(1, 0), step=0)
        new_task.bid_deadline_step = 5

        self.agent._handle_cfp(make_cfp_message(new_task, step=3))

        self.assertEqual(task.status, TaskStatus.OPEN)
        self.assertEqual(task.bid_deadline_step, 5)
        self.assertNotIn(task.task_id, self.agent._timed_out_tasks)

    def test_pending_task_result_is_not_overwritten(self):
        task = hunt_task(manager="m1", cell=(1, 0), step=0)
        assign(task, "a1")

        self.agent.tasks[task.task_id] = task
        self.agent.active_task = task
        self.agent.has_arrow = False

        for result in (TaskOutcome.HIT_NONLETHAL, "bump"):
            self.agent._task_result = result

            self.assertIsNone(self.agent._execute_task(1))
            self.assertEqual(self.agent._task_result, result)
            self.assertIs(self.agent.active_task, task)


class CNPIntegrationTests(unittest.TestCase):
    """End-to-end integration tests for Variant C under MULTI_WORLD_CONFIG."""

    def test_two_hp_wumpus_coordination_under_multi_config(self):
        import main

        world, agents, _, bus = main._initialize_simulation(0, "multi", "cnp")
        self.assertEqual(world.wumpus_hp, 2)
        self.assertTrue(world.allow_arrow_resupply)
        self.assertEqual(len(agents), 4)
        self.assertTrue(all(isinstance(a, CNPMultiAgent) for a in agents.values()))

        # Deterministic setup: single 2-HP Wumpus at (1, 1) surrounded by safe cells.
        world.pits = set()
        world.wumpuses = {(1, 1)}
        world._wumpus_health = {(1, 1): 2}
        world.gold = {(3, 3)}
        for agent in agents.values():
            agent.wumpus_hp = 2
            agent.target_gold = 1
            agent.safe.update({(0, 0), (1, 0), (0, 1), (2, 0), (0, 2)})
            agent.no_pit.update({(x, y) for x in range(4) for y in range(4)})
            agent.no_wumpus.update({(0, 0), (1, 0), (0, 1), (2, 0), (0, 2)})
            agent.stench_positions.update({(1, 0), (0, 1)})
            agent.team_visited.update({(0, 0), (1, 0), (0, 1), (2, 0), (0, 2)})

        observed_outcomes = []
        observed_types = set()
        while not world.is_done() and world.step_count < 80:
            _, _ = main._simulation_step(world, agents, bus)
            for msg in bus.messages:
                observed_types.add(msg.msg_type)
                if msg.msg_type == MessageType.DONE:
                    observed_outcomes.append(msg.payload["outcome"])

        self.assertIn(MessageType.CFP, observed_types)
        self.assertGreater(bus.message_count, 0)
        self.assertNotIn((1, 1), world.wumpuses)
        self.assertTrue(
            TaskOutcome.KILLED in observed_outcomes
            or TaskOutcome.HIT_NONLETHAL in observed_outcomes
        )

    def test_contractor_death_and_timeout_recovery(self):
        import main

        world, agents, _, bus = main._initialize_simulation(0, "multi", "cnp")
        manager = agents["agent_1"]
        task = create_task("agent_1", TaskType.EXPLORE, (2, 0), created_step=0)
        task.assigned_slots["agent_2"] = world.step_count + 1
        task.sync_status()
        manager.tasks[task.task_id] = task

        # Simulate contractor death on agent_2
        world.agents["agent_2"].alive = False
        world.agents["agent_2"].position = (1, 0)
        bus.send(
            Message(
                sender_id="agent_2",
                msg_type=MessageType.AGENT_DEAD,
                payload={"pos": (1, 0)},
                step=world.step_count,
            )
        )
        main._simulation_step(world, agents, bus)
        self.assertIn("agent_2", manager._dead_agents)
        self.assertNotIn("agent_2", task.assigned_slots)
        self.assertEqual(task.status, TaskStatus.OPEN)

        # Simulate contractor timeout on agent_3
        timeout_task = create_task("agent_1", TaskType.EXPLORE, (3, 0), created_step=0)
        timeout_task.assigned_slots["agent_3"] = world.step_count + 1
        timeout_task.sync_status()
        manager.tasks[timeout_task.task_id] = timeout_task

        main._simulation_step(world, agents, bus)
        self.assertNotIn("agent_3", timeout_task.assigned_slots)
        self.assertEqual(timeout_task.status, TaskStatus.OPEN)

    def test_determinism_same_seed_produces_identical_result(self):
        import main

        first = main.run_episode(seed=42, verbose=False, mode="multi", variant="cnp")
        second = main.run_episode(seed=42, verbose=False, mode="multi", variant="cnp")
        self.assertEqual(first, second)
        self.assertGreater(first["message_count"], 0)

    def test_forty_seeds_termination_and_safety_invariants(self):
        import main

        for seed in range(40):
            with self.subTest(seed=seed):
                res = main.run_episode(
                    seed=seed, verbose=False, mode="multi", variant="cnp"
                )
                self.assertEqual(res["mode"], "multi")
                self.assertEqual(res["variant"], "cnp")
                self.assertEqual(res["num_agents"], 4)
                self.assertLessEqual(res["steps"], res["max_steps"])
                self.assertGreater(res["message_count"], 0)
                self.assertGreaterEqual(res["gold_returned"], 0)
                self.assertGreaterEqual(res["gold_collected"], res["gold_returned"])
                self.assertLessEqual(res["gold_collected"], res["target_gold"])
                self.assertTrue(0 <= res["dead_agents"] <= 4)
                self.assertTrue(0 <= res["timed_out_agents"] <= 4 - res["dead_agents"])
                self.assertEqual(res["alive"], not res["all_dead"])
                self.assertTrue(
                    res["escaped"]
                    or res["all_dead"]
                    or res["steps"] >= res["max_steps"]
                )


if __name__ == "__main__":
    unittest.main()
