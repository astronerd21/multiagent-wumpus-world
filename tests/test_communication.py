import unittest

from src.communication.message_bus import Message, MessageType, MessageBus
from src.environment.models import AgentState, Direction


class MessageBusTests(unittest.TestCase):
    def setUp(self):
        self.bus = MessageBus()
        self.agents = {
            "a1": AgentState(agent_id="a1"),
            "a2": AgentState(agent_id="a2"),
            "a3": AgentState(agent_id="a3"),
            "a4": AgentState(agent_id="a4"),
        }

    def test_broadcast_reaches_all_other_agents(self):
        message = Message(
            sender_id="a1",
            msg_type=MessageType.CELL_PERCEPT,
            payload={"pos": (1, 0), "breeze": True, "stench": False},
            step=1,
        )

        self.bus.send(message)
        inboxes = self.bus.deliver(self.agents, step=2)

        self.assertEqual(inboxes["a1"], [])
        self.assertEqual(inboxes["a2"], [message])
        self.assertEqual(inboxes["a3"], [message])
        self.assertEqual(inboxes["a4"], [message])
        self.assertEqual(self.bus.message_count, 1)

    def test_unicast_reaches_only_recipient(self):
        message = Message(
            sender_id="a1",
            msg_type=MessageType.GOLD_PICKED,
            payload={"pos": (2, 0)},
            step=1,
            recipient_id="a3",
        )

        self.bus.send(message)
        inboxes = self.bus.deliver(self.agents, step=2)

        self.assertEqual(inboxes["a1"], [])
        self.assertEqual(inboxes["a2"], [])
        self.assertEqual(inboxes["a3"], [message])
        self.assertEqual(inboxes["a4"], [])

    def test_dead_and_escaped_agents_receive_no_messages(self):
        self.agents["a3"].alive = False
        self.agents["a4"].escaped = True

        message = Message(
            sender_id="a1",
            msg_type=MessageType.AGENT_DEAD,
            payload={"pos": (2, 1)},
            step=1,
        )

        self.bus.send(message)
        inboxes = self.bus.deliver(self.agents, step=2)

        self.assertEqual(inboxes["a2"], [message])
        self.assertNotIn("a3", inboxes)
        self.assertNotIn("a4", inboxes)

    def test_unicast_excludes_inactive_agents_and_sender(self):
        self.agents["a3"].alive = False
        self.agents["a4"].escaped = True

        for recipient in ("a1", "a3", "a4"):
            message = Message(
                sender_id="a1",
                msg_type=MessageType.GOLD_PICKED,
                payload={"pos": (2, 0)},
                step=1,
                recipient_id=recipient,
            )
            self.bus.send(message)

        inboxes = self.bus.deliver(self.agents, step=2)

        self.assertEqual(inboxes["a1"], [])
        self.assertEqual(inboxes["a2"], [])
        self.assertNotIn("a3", inboxes)
        self.assertNotIn("a4", inboxes)
        self.assertEqual(self.bus.message_count, 3)

    def test_messages_are_delivered_in_send_order(self):
        first = Message(
            sender_id="a1",
            msg_type=MessageType.CELL_PERCEPT,
            payload={"pos": (1, 0), "breeze": False, "stench": False},
            step=1,
        )
        second = Message(
            sender_id="a2",
            msg_type=MessageType.SHOT_RESULT,
            payload={
                "shooter_pos": (2, 0),
                "direction": Direction.EAST,
                "hit_wumpus": True,
                "scream": False,
            },
            step=1,
        )

        self.bus.send(first)
        self.bus.send(second)

        inboxes = self.bus.deliver(self.agents, step=2)

        self.assertEqual(inboxes["a3"], [first, second])
        self.assertEqual(inboxes["a4"], [first, second])
        self.assertEqual(self.bus.message_count, 2)

    def test_future_messages_are_buffered(self):
        message = Message(
            sender_id="a1",
            msg_type=MessageType.GOLD_PICKED,
            payload={"pos": (2, 0)},
            step=2,
        )

        self.bus.send(message)

        inboxes = self.bus.deliver(self.agents, step=1)
        self.assertEqual(inboxes["a2"], [])
        inboxes = self.bus.deliver(self.agents, step=2)
        self.assertEqual(inboxes["a2"], [])
        inboxes = self.bus.deliver(self.agents, step=3)
        self.assertEqual(inboxes["a2"], [message])

    def test_messages_are_delivered_only_once(self):
        message = Message(
            sender_id="a1",
            msg_type=MessageType.GOLD_PICKED,
            payload={"pos": (2, 0)},
            step=1,
        )

        self.bus.send(message)

        inboxes = self.bus.deliver(self.agents, step=1)
        self.assertEqual(inboxes["a2"], [])
        inboxes = self.bus.deliver(self.agents, step=2)
        self.assertEqual(inboxes["a2"], [message])
        inboxes = self.bus.deliver(self.agents, step=3)
        self.assertEqual(inboxes["a2"], [])

        self.assertEqual(self.bus.message_count, 1)

    def test_messages_are_not_delivered_in_same_step(self):
        message = Message(
            sender_id="a1",
            msg_type=MessageType.GOLD_PICKED,
            payload={"pos": (2, 0)},
            step=1,
        )

        self.bus.send(message)
        inboxes = self.bus.deliver(self.agents, step=1)

        for agent_id in self.agents:
            self.assertEqual(inboxes[agent_id], [])

        inboxes = self.bus.deliver(self.agents, step=2)
        self.assertEqual(inboxes["a2"], [message])


if __name__ == "__main__":
    unittest.main()
