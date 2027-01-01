from src.agents.multi_agent import LogicalMultiAgent
from src.environment.models import Action, Direction, Percept
from dataclasses import replace
from src.communication.message_bus import Message, MessageType
from src.communication.cnp import (
    CNPTask,
    TaskType,
    TaskStatus,
    create_task,
    make_cfp_message,
    deduplicate_cfps,
    make_bid_message,
    Bid,
    record_bid,
    select_winners,
    make_accept_message,
    make_reject_message,
    make_cancel_message,
    TaskOutcome,
    make_done_message,
    apply_done,
    apply_cancel,
    expire_assigned_slots,
    reopen_bidding,
)


class CNPMultiAgent(LogicalMultiAgent):
    """
    Multi-agent extension using the Contract Net Protocol (CNP)
    for decentralized task allocation and execution.
    """

    def __init__(
        self,
        agent_id: str,
        world_width: int,
        world_height: int,
        target_gold: int,
        start_pos: tuple[int, int] = (0, 0),
        direction: Direction = Direction.EAST,
        profile: Direction | None = None,
        allow_arrow_resupply: bool = False,
        wumpus_hp: int = 2,
    ):
        super().__init__(
            agent_id=agent_id,
            world_width=world_width,
            world_height=world_height,
            target_gold=target_gold,
            start_pos=start_pos,
            direction=direction,
            profile=profile,
            allow_arrow_resupply=allow_arrow_resupply,
        )

        self.wumpus_hp = wumpus_hp

        self.tasks: dict[str, CNPTask] = {}
        self.pending_bid: CNPTask | None = None
        self.active_task: CNPTask | None = None

        # CNP message buffers
        self._cnp_inbox: list[Message] = []
        self._cnp_outbox: list[Message] = []

        self._step = 0
        self._task_result: TaskOutcome | str | None = None

        self._pending_bid_deadline: int | None = None
        self._dead_agents: set[str] = set()
        self._timed_out_tasks: set[str] = set()

    def receive_messages(self, messages: list[Message]) -> None:
        for message in messages:
            if message.sender_id == self.agent_id:
                continue

            if message.msg_type in (
                MessageType.CFP,
                MessageType.BID,
                MessageType.ACCEPT,
                MessageType.REJECT,
                MessageType.DONE,
                MessageType.CANCEL,
                MessageType.AGENT_DEAD,
            ):
                self._cnp_inbox.append(message)

        super().receive_messages(messages)

    def drain_outbox(self, step: int) -> list[Message]:
        """Collect belief-sharing and CNP messages and clear the outbox."""
        self._step = step

        # Report the pending task result
        if isinstance(self._task_result, TaskOutcome):
            self._finish_task(self._task_result, step)
        elif self._task_result is not None:
            self._cancel_task(self._task_result, step)

        self._task_result = None

        # Process CNP negotiation
        self._process_cnp_messages(step)
        self._close_resolved_tasks()
        self._expire_tasks(step)
        self._award_tasks(step)
        self._reopen_tasks(step)
        self._announce_tasks(step)
        self._send_bid(step)

        messages = super().drain_outbox(step)

        for message in self._cnp_outbox:
            messages.append(replace(message, step=step))

        self._cnp_outbox.clear()

        return messages

    def _announce_tasks(self, step: int) -> None:
        """Announce uncovered exploration or Wumpus tasks."""
        # No new tasks if all gold is collected
        if self.team_gold_count >= self.target_gold:
            return

        targets = self._explore_targets()

        # Hunt Wumpuses if no safe exploration targets remain
        if targets:
            task_type = TaskType.EXPLORE
        else:
            targets = self._confirmed_wumpus_cells()
            task_type = TaskType.HUNT_WUMPUS

        for cell in sorted(targets):

            task_exists = False

            for task in self.tasks.values():
                if (
                    task.task_type == task_type
                    and task.target_cell == cell
                    and task.status != TaskStatus.CLOSED
                ):
                    task_exists = True
                    break

            if task_exists:
                continue

            task = create_task(
                manager_id=self.agent_id,
                task_type=task_type,
                target_cell=cell,
                created_step=step,
                wumpus_hp=self.wumpus_hp,
            )

            self.tasks[task.task_id] = task
            self._cnp_outbox.append(make_cfp_message(task, step))

    def _handle_cfp(self, message: Message) -> None:
        """Store tasks announced by other agents."""
        # Ignore CFPs from dead managers
        if message.sender_id in self._dead_agents:
            return

        payload = message.payload

        if payload["task_id"] in self.tasks:
            task = self.tasks[payload["task_id"]]

            # Do not reopen permanently closed tasks
            if task.status == TaskStatus.CLOSED:
                if task.task_id not in self._timed_out_tasks:
                    return

            # Update the task (if bidding is reopened)
            if payload["bid_deadline_step"] > task.bid_deadline_step:
                task.bid_deadline_step = payload["bid_deadline_step"]
                task.slots_needed = min(task.slots_needed, payload["slots_needed"])
                task.status = TaskStatus.OPEN
                task.sync_status()
                self._timed_out_tasks.discard(task.task_id)

            return

        task = CNPTask(
            task_id=payload["task_id"],
            manager_id=payload["manager_id"],
            task_type=payload["task_type"],
            target_cell=payload["target_cell"],
            slots_needed=payload["slots_needed"],
            created_step=payload["created_step"],
            bid_deadline_step=payload["bid_deadline_step"],
        )

        self.tasks[task.task_id] = task

    def _deduplicate_tasks(self) -> None:
        winners = deduplicate_cfps(self.tasks.values())

        for task in self.tasks.values():
            if (
                task.status == TaskStatus.OPEN
                and not task.assigned_slots
                and task.task_id != winners[task.key].task_id
            ):
                task.status = TaskStatus.CLOSED

                # Clear pending bids for duplicate tasks
                if self.pending_bid is task:
                    self.pending_bid = None
                    self._pending_bid_deadline = None

    def _task_path(self, task: CNPTask) -> list[tuple[int, int]] | None:
        """Find a safe path"""
        target = task.target_cell

        # Exploration task
        if task.task_type == TaskType.EXPLORE:
            if target in self.safe and target not in self.hazards:
                return self._find_path(self.pos, {target})
            return None

        # Wumpus hunting task
        if task.task_type != TaskType.HUNT_WUMPUS or not self.has_arrow:
            return None

        return self._firing_path(target)

    def _firing_path(self, target: tuple[int, int]) -> list[tuple[int, int]] | None:
        """Find a safe path to a firing position."""
        firing_positions = set()

        for cell in self.safe - self.hazards:
            if cell == target:
                continue
            if cell[0] != target[0] and cell[1] != target[1]:
                continue

            direction = self._direction_towards(cell, target)
            ray = self._ray_from(cell, direction)

            path_clear = True

            for pos in ray:
                if pos == target:
                    break
                if pos not in self.no_wumpus:
                    path_clear = False
                    break

            if path_clear:
                firing_positions.add(cell)

        return self._find_path(self.pos, firing_positions)

    def _send_bid(self, step: int) -> None:
        """Bid the cheapest available task"""

        if self.pending_bid is not None or self.active_task is not None:
            return
        if self.team_gold_count >= self.target_gold:
            return
        if self._returning_for_arrow:
            return

        best_task = None
        best_cost = float("inf")

        for task_id in sorted(self.tasks):
            task = self.tasks[task_id]

            if task.manager_id == self.agent_id:
                continue
            if task.status != TaskStatus.OPEN or task.open_slots == 0:
                continue
            if step >= task.bid_deadline_step:
                continue

            path = self._task_path(task)

            if path is None:
                continue

            # bid cost
            cost = len(self._path_to_actions(path))

            if cost < best_cost:
                best_task = task
                best_cost = cost

        if best_task is not None:
            self.pending_bid = best_task
            self._pending_bid_deadline = best_task.bid_deadline_step

            self._cnp_outbox.append(
                make_bid_message(
                    task_id=best_task.task_id,
                    bidder_id=self.agent_id,
                    manager_id=best_task.manager_id,
                    cost=best_cost,
                    step=step,
                )
            )

    def _handle_bid(self, message: Message, step: int) -> None:
        """Record a received bid."""
        # Ignore bids from dead agents
        if message.sender_id in self._dead_agents:
            return

        payload = message.payload
        task = self.tasks.get(payload["task_id"])

        # Only manage own open tasks
        if task is None or task.manager_id != self.agent_id:
            return

        bid = Bid(
            task_id=payload["task_id"],
            bidder_id=payload["bidder_id"],
            cost=payload["cost"],
        )

        record_bid(task, bid, current_step=step)

    def _award_tasks(self, step: int) -> None:
        """Manager: Select contractors and send bid results."""

        for task in self.tasks.values():
            # Skip tasks that are not ready
            if task.manager_id != self.agent_id:
                continue
            if task.status != TaskStatus.OPEN:
                continue
            if step < task.bid_deadline_step:
                continue

            result = select_winners(task, current_step=step)

            # Send accepted bids
            for bid in result.accepted:
                self._cnp_outbox.append(
                    make_accept_message(
                        task_id=task.task_id,
                        manager_id=self.agent_id,
                        contractor_id=bid.bidder_id,
                        expires_at_step=task.assigned_slots[bid.bidder_id],
                        step=step,
                    )
                )

            # Send rejected bids
            for bid in result.rejected:
                self._cnp_outbox.append(
                    make_reject_message(
                        task_id=task.task_id,
                        manager_id=self.agent_id,
                        bidder_id=bid.bidder_id,
                        step=step,
                    )
                )

    def _handle_accept(self, message: Message, step: int) -> None:
        """Contractor: Handle an accepted bid."""
        task_id = message.payload["task_id"]
        reason = None

        if self.active_task is not None:
            if self.active_task.task_id == task_id:
                return

            reason = "already_busy"

        elif (
            self.pending_bid is None
            or self.pending_bid.task_id != task_id
            or self.pending_bid.manager_id != message.sender_id
        ):
            reason = "no_pending_bid"

        elif self.pending_bid.status == TaskStatus.CLOSED:
            reason = "task_closed"
            self.pending_bid = None
            self._pending_bid_deadline = None

        # Cancel invalid assignments
        if reason is not None:
            self._cnp_outbox.append(
                make_cancel_message(
                    task_id=task_id,
                    contractor_id=self.agent_id,
                    manager_id=message.sender_id,
                    reason=reason,
                    step=step,
                )
            )
            return

        # Activate the assigned task
        self.active_task = self.pending_bid
        self.pending_bid = None
        self._pending_bid_deadline = None

        self.active_task.assigned_slots[self.agent_id] = message.payload[
            "expires_at_step"
        ]
        self.active_task.sync_status()
        self.action_queue.clear()

    def _handle_reject(self, message: Message) -> None:
        """Contractor: Clear a rejected pending bid."""
        if (
            self.pending_bid is not None
            and self.pending_bid.task_id == message.payload["task_id"]
            and self.pending_bid.manager_id == message.sender_id
        ):
            self.pending_bid = None
            self._pending_bid_deadline = None

    def _finish_task(self, outcome: TaskOutcome, step: int) -> None:
        """Contractor: Report task completion."""

        if self.active_task is None:
            return

        task = self.active_task

        self._cnp_outbox.append(
            make_done_message(
                task_id=task.task_id,
                contractor_id=self.agent_id,
                manager_id=task.manager_id,
                outcome=outcome,
                step=step,
            )
        )

        apply_done(task, self.agent_id, outcome)
        self.active_task = None
        self.action_queue.clear()

    def _cancel_task(self, reason: str, step: int) -> None:
        """Contractor: Cancel the active task."""
        if self.active_task is None:
            return

        task = self.active_task

        self._cnp_outbox.append(
            make_cancel_message(
                task_id=task.task_id,
                contractor_id=self.agent_id,
                manager_id=task.manager_id,
                reason=reason,
                step=step,
            )
        )

        apply_cancel(task, self.agent_id)
        self.active_task = None
        self.action_queue.clear()

    def _execute_task(self, step: int) -> Action | None:
        """Contractor: Execute the assigned task."""
        if self._task_result is not None:
            return None
        if self.active_task is None:
            return None

        task = self.active_task
        target = task.target_cell

        if task.task_type == TaskType.EXPLORE:
            if target in self.visited or target in self.team_visited:
                self._finish_task(TaskOutcome.EXPLORED, step)
                return None
        elif target in self.no_wumpus:
            self._finish_task(TaskOutcome.STALE_CLEARED, step)
            return None

        path = self._task_path(task)

        if path is None:
            self._cancel_task("invalid_path", step)
            return None

        # Move towards the target
        if len(path) > 1:
            actions = self._path_to_actions(path)
            self.last_action = actions[0]
            return self.last_action

        if task.task_type != TaskType.HUNT_WUMPUS:
            return None
        # Turn towards the Wumpus
        direction = self._direction_towards(self.pos, target)
        turns = self._turn_actions(direction)

        if turns:
            self.last_action = turns[0]
            return self.last_action

        self.shot_path = self._ray_from(self.pos, self.direction)
        self.last_action = Action.SHOOT
        return Action.SHOOT

    def perceive(self, percept: Percept) -> None:
        """Update beliefs and evaluate CNP task results."""
        previous_action = self.last_action
        task = self.active_task

        shot_candidates = set()

        if previous_action == Action.SHOOT:
            shot_candidates = self._shot_target_candidates()

        super().perceive(percept)

        if task is None:
            return
        if percept.bump:
            self._task_result = "bump"
            return

        # Check exploration completion
        if task.task_type == TaskType.EXPLORE:
            if self.pos == task.target_cell:
                self._task_result = TaskOutcome.EXPLORED
                return

        # Evaluate the shot result
        if task.task_type == TaskType.HUNT_WUMPUS:
            if previous_action == Action.SHOOT:
                if not percept.hit_wumpus:
                    self._task_result = "miss"
                elif shot_candidates != {task.target_cell}:
                    self._task_result = "ambiguous_hit"
                elif percept.scream:
                    self._task_result = TaskOutcome.KILLED
                else:
                    self._task_result = TaskOutcome.HIT_NONLETHAL

    def _handle_done(self, message: Message) -> None:
        """Manager: Process a completed task."""
        payload = message.payload
        task = self.tasks.get(payload["task_id"])

        if task is not None and task.manager_id == self.agent_id:
            apply_done(
                task,
                message.sender_id,
                payload["outcome"],
            )

    def _handle_cancel(self, message: Message) -> None:
        """Manager: Release a cancelled assignment."""
        task = self.tasks.get(message.payload["task_id"])

        if task is not None and task.manager_id == self.agent_id:
            apply_cancel(task, message.sender_id)

    def _close_resolved_tasks(self) -> None:
        """Close tasks resolved."""
        for task in self.tasks.values():
            target = task.target_cell

            if task.task_type == TaskType.EXPLORE:
                if target in self.visited or target in self.team_visited:
                    apply_done(task, self.agent_id, TaskOutcome.EXPLORED)
                    self._timed_out_tasks.discard(task.task_id)
            elif target in self.no_wumpus:
                apply_done(task, self.agent_id, TaskOutcome.STALE_CLEARED)
                self._timed_out_tasks.discard(task.task_id)

            # Clear pending bids for closed tasks
            if task.status == TaskStatus.CLOSED and self.pending_bid is task:
                self.pending_bid = None
                self._pending_bid_deadline = None

    def _handle_agent_dead(self, message: Message) -> None:
        """Release tasks and bids affected by an agent's death."""
        dead_id = message.sender_id
        self._dead_agents.add(dead_id)

        if self.pending_bid is not None and self.pending_bid.manager_id == dead_id:
            self.pending_bid = None
            self._pending_bid_deadline = None
        if self.active_task is not None and self.active_task.manager_id == dead_id:
            self.active_task = None
            self.action_queue.clear()

        for task in self.tasks.values():
            if task.manager_id == dead_id:
                task.status = TaskStatus.CLOSED
                self._timed_out_tasks.discard(task.task_id)
                task.bids.clear()
                task.assigned_slots.clear()
            elif task.manager_id == self.agent_id:
                task.bids.pop(dead_id, None)
                apply_cancel(task, dead_id)

    def _expire_tasks(self, step: int) -> None:
        """Handle bid timeouts and expired assignments."""

        # Clear unanswered bids
        if self.pending_bid is not None and self._pending_bid_deadline is not None:
            if step >= self._pending_bid_deadline + 1:
                if self.pending_bid.bid_deadline_step <= self._pending_bid_deadline:
                    self.pending_bid.status = TaskStatus.CLOSED
                    self._timed_out_tasks.add(self.pending_bid.task_id)

                self.pending_bid = None
                self._pending_bid_deadline = None

        if self.active_task is not None:
            expires_at = self.active_task.assigned_slots.get(self.agent_id)
            if expires_at is not None and step >= expires_at:
                self._cancel_task("timeout", step)

        # Release expired contractor slots
        for task in self.tasks.values():
            if task.manager_id == self.agent_id:
                expire_assigned_slots(task, step)

    def _reopen_tasks(self, step: int) -> None:
        """Manager: Reannounce tasks."""
        if self.team_gold_count >= self.target_gold:
            return

        for task in self.tasks.values():
            if task.manager_id != self.agent_id:
                continue
            if task.status == TaskStatus.CLOSED:
                continue
            if task.open_slots == 0 or step < task.bid_deadline_step:
                continue
            if reopen_bidding(task, current_step=step):
                self._cnp_outbox.append(make_cfp_message(task, step))

    def _process_cnp_messages(self, step: int) -> None:
        """Process received CNP messages."""
        messages = self._cnp_inbox.copy()
        self._cnp_inbox.clear()

        for message in messages:
            if message.msg_type == MessageType.AGENT_DEAD:
                self._handle_agent_dead(message)

        # Process task announcements
        for message in messages:
            if message.msg_type == MessageType.CFP:
                self._handle_cfp(message)

        self._deduplicate_tasks()

        # Process negotiation and task results
        for message in messages:
            if message.msg_type == MessageType.BID:
                self._handle_bid(message, step)
            elif message.msg_type == MessageType.REJECT:
                self._handle_reject(message)
            elif message.msg_type == MessageType.DONE:
                self._handle_done(message)
            elif message.msg_type == MessageType.CANCEL:
                self._handle_cancel(message)

        # Process ACCEPT messages in deterministic
        accepts = []
        for message in messages:
            if message.msg_type == MessageType.ACCEPT:
                accepts.append(message)

        accepts.sort(key=lambda msg: (msg.step, msg.sender_id, msg.payload["task_id"]))

        for message in accepts:
            self._handle_accept(message, step)

    def choose_action(self) -> Action:
        if self.team_gold_count >= self.target_gold:
            self._cancel_task("returning_home", self._step)
            self.action_queue.clear()
            return super().choose_action()

        # Keep gold collection priority
        if self.last_percept.glitter:
            return super().choose_action()

        action = self._execute_task(self._step)

        if action is not None:
            return action

        return super().choose_action()

    def _reserved_wumpus_cells(self) -> set[tuple[int, int]]:
        """Find Wumpus targets reserved by CNP tasks."""
        cells = set()

        for task in self.tasks.values():
            if task.task_type == TaskType.HUNT_WUMPUS:
                if task.status != TaskStatus.CLOSED:
                    cells.add(task.target_cell)

        return cells

    def _choose_shooting_action(self) -> Action | None:
        """Avoid fallback shots at reserved Wumpus targets."""

        if not self.has_arrow:
            return None

        reserved = self._reserved_wumpus_cells()

        if not reserved:
            return super()._choose_shooting_action()

        targets = self._confirmed_wumpus_cells() - reserved

        for target in sorted(targets):
            path = self._firing_path(target)

            if path is None:
                continue
            if len(path) > 1:
                return self._queue_and_pop(self._path_to_actions(path))

            turns = self._turn_actions(self._direction_towards(self.pos, target))

            if turns:
                return self._queue_and_pop(turns)

            self.shot_path = self._ray_from(self.pos, self.direction)
            self.last_action = Action.SHOOT
            return Action.SHOOT

        return None
