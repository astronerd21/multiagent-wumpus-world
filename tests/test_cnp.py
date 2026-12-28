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
from src.communication.message_bus import MessageBus, MessageType
from src.environment.models import AgentState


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

        # Direkte Manipulation von task.bids an record_bid vorbei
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

        # Bewusstes Verhalten: finale Meldungen schließen auch von Dritten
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


if __name__ == "__main__":
    unittest.main()
