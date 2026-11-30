import asyncio
import bisect
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from queue import Empty, Queue
from typing import SupportsIndex, overload
from urllib.parse import urlparse

import httpx
import websockets
from websockets.exceptions import ConnectionClosed

from openhands.sdk.agent.base import AgentBase
from openhands.sdk.conversation.base import BaseConversation, ConversationStateProtocol
from openhands.sdk.conversation.conversation_stats import ConversationStats
from openhands.sdk.conversation.events_list_base import EventsListBase
from openhands.sdk.conversation.exceptions import (
    ConversationRunError,
    WebSocketConnectionError,
)
from openhands.sdk.conversation.secret_registry import SecretValue
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.conversation.types import (
    ConversationCallbackType,
    ConversationID,
    StuckDetectionThresholds,
)
from openhands.sdk.conversation.visualizer import (
    ConversationVisualizerBase,
    DefaultConversationVisualizer,
)
from openhands.sdk.event.base import Event
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.event.conversation_state import (
    FULL_STATE_KEY,
    ConversationStateUpdateEvent,
)
from openhands.sdk.event.llm_completion_log import LLMCompletionLogEvent
from openhands.sdk.hooks import (
    HookConfig,
    HookEventProcessor,
    HookEventType,
    HookManager,
)
from openhands.sdk.llm import LLM, Message, TextContent
from openhands.sdk.logger import DEBUG, get_logger
from openhands.sdk.observability.laminar import observe
from openhands.sdk.security.analyzer import SecurityAnalyzerBase
from openhands.sdk.security.confirmation_policy import (
    ConfirmationPolicyBase,
)
from openhands.sdk.workspace import LocalWorkspace, RemoteWorkspace


logger = get_logger(__name__)


def _send_request(
    client: httpx.Client,
    method: str,
    url: str,
    acceptable_status_codes: set[int] | None = None,
    **kwargs,
) -> httpx.Response:
    try:
        response = client.request(method, url, **kwargs)
        if acceptable_status_codes and response.status_code in acceptable_status_codes:
            return response
        response.raise_for_status()
        return response
    except httpx.HTTPStatusError as e:
        content = None
        try:
            content = e.response.json()
        except Exception:
            content = e.response.text
        logger.error(
            "HTTP request failed (%d %s): %s",
            e.response.status_code,
            e.response.reason_phrase,
            content,
            exc_info=True,
        )
        raise e
    except httpx.RequestError as e:
        logger.error(f"Request failed: {e}", exc_info=DEBUG)
        raise e


# WebSocket close codes that must not be retried: the session is invalid
# (4001 = authentication failed, 4004 = conversation/agent server not found).
FATAL_WS_CLOSE_CODES = frozenset({4001, 4004})

# Maximum size of a single incoming event message. The websockets default of
# 1 MiB is far too small: one tool observation can embed whole files or
# multi-MB command output (the largest event observed in evaluation logs was
# ~63 MB). 256 MiB bounds client-side memory while leaving ample headroom.
# Pass ``None`` to disable the limit entirely.
DEFAULT_WS_MAX_MESSAGE_SIZE = 256 * 1024 * 1024


def _websocket_close_code(exc: ConnectionClosed) -> int | None:
    """Return the close code carried by a ConnectionClosed exception, if any."""
    for close_frame in (exc.rcvd, exc.sent):
        if close_frame is not None:
            return close_frame.code
    return None


class WebSocketCallbackClient:
    """Minimal WS client: connects, forwards events, retries on error."""

    host: str
    conversation_id: str
    callback: ConversationCallbackType
    api_key: str | None
    max_message_size: int | None
    on_reconnect: Callable[[], object] | None
    failure_reason: str | None
    _thread: threading.Thread | None
    _stop: threading.Event
    _ready: threading.Event

    # Maximum size (bytes) of an incoming WebSocket message. Kept well above
    # the largest observed events for headroom; ``None`` disables the limit.
    max_message_size: int | None = DEFAULT_WS_MAX_MESSAGE_SIZE

    def __init__(
        self,
        host: str,
        conversation_id: str,
        callback: ConversationCallbackType,
        api_key: str | None = None,
        max_message_size: int | None = DEFAULT_WS_MAX_MESSAGE_SIZE,
        on_reconnect: Callable[[], object] | None = None,
    ):
        self.host = host
        self.conversation_id = conversation_id
        self.callback = callback
        self.api_key = api_key
        self.max_message_size = max_message_size
        self.on_reconnect = on_reconnect
        self.failure_reason = None
        self._thread = None
        self._stop = threading.Event()
        self._ready = threading.Event()

    def start(self) -> None:
        if self._thread:
            return
        self.failure_reason = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._thread:
            return
        self._stop.set()
        self._thread.join(timeout=5)
        self._thread = None

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        """Wait for WebSocket subscription to complete.

        The server sends a ConversationStateUpdateEvent immediately after
        subscription completes. This method blocks until that event is received,
        the client is stopped, or the timeout expires.

        Args:
            timeout: Maximum time to wait in seconds. None means wait forever.

        Returns:
            True if the WebSocket is ready, False if stopped or timeout expired.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            # Calculate remaining timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                wait_timeout = min(0.05, remaining)
            else:
                wait_timeout = 0.05

            # Wait efficiently using Event.wait() instead of sleep
            if self._ready.wait(timeout=wait_timeout):
                return True

            # Check if stopped
            if self._stop.is_set():
                return False

    def _run(self) -> None:
        try:
            asyncio.run(self._client_loop())
        except RuntimeError:
            # Fallback in case of an already running loop in rare environments
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._client_loop())
            loop.close()

    async def _client_loop(self) -> None:
        parsed = urlparse(self.host)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        base = f"{ws_scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        ws_url = f"{base}/sockets/events/{self.conversation_id}"

        # Add API key as query parameter if provided
        if self.api_key:
            ws_url += f"?session_api_key={self.api_key}"

        delay = 1.0
        has_connected = False
        while not self._stop.is_set():
            try:
                async with websockets.connect(
                    ws_url, max_size=self.max_message_size
                ) as ws:
                    delay = 1.0
                    connection_ready = False
                    async for message in ws:
                        if self._stop.is_set():
                            break
                        try:
                            event = Event.model_validate(json.loads(message))

                            # The server sends a ConversationStateUpdateEvent
                            # immediately after subscription completes. Use it as
                            # the connection-ready signal and, for reconnects,
                            # replay the events missed while disconnected.
                            if (
                                isinstance(event, ConversationStateUpdateEvent)
                                and not connection_ready
                            ):
                                connection_ready = True
                                if has_connected:
                                    await self._handle_reconnect()
                                else:
                                    has_connected = True
                                    self._ready.set()

                            self.callback(event)
                        except Exception:
                            logger.exception(
                                "ws_event_processing_error", stack_info=True
                            )
            except ConnectionClosed as exc:
                close_code = _websocket_close_code(exc)
                if close_code == 1009:
                    # The server sent a message larger than max_message_size.
                    # The connection is unusable; reconnect would hit the same
                    # frame again, so stop and surface the reason.
                    self.failure_reason = (
                        "WebSocket message too big (close code 1009) for "
                        f"conversation {self.conversation_id}; the SDK receive "
                        f"limit is {self.max_message_size} bytes."
                    )
                    logger.error(self.failure_reason)
                    self._stop.set()
                    break
                if close_code in FATAL_WS_CLOSE_CODES:
                    logger.debug("ws_connection_closed_fatal", exc_info=True)
                    self._stop.set()
                    break
                logger.debug("ws_connection_closed_retry", exc_info=True)
                await self._sleep_before_retry(delay)
                delay = min(delay * 2, 30.0)
            except Exception:
                logger.debug("ws_connect_retry", exc_info=True)
                await self._sleep_before_retry(delay)
                delay = min(delay * 2, 30.0)

    async def _handle_reconnect(self) -> None:
        """Notify the owner that the stream reconnected after a gap."""
        if self.on_reconnect is None:
            return
        try:
            await asyncio.to_thread(self.on_reconnect)
        except Exception:
            logger.exception("ws_reconnect_callback_error", stack_info=True)

    async def _sleep_before_retry(self, delay: float) -> None:
        """Sleep for ``delay`` seconds, waking early if the client is stopped."""
        deadline = time.monotonic() + delay
        while not self._stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.1, remaining))


class RemoteEventsList(EventsListBase):
    """A list-like, read-only view of remote conversation events.

    On first access it fetches existing events from the server. Afterwards,
    it relies on the WebSocket stream to incrementally append new events.
    """

    _client: httpx.Client
    _conversation_id: str
    _cached_events: list[Event]
    _cached_event_ids: set[str]
    _lock: threading.RLock

    def __init__(self, client: httpx.Client, conversation_id: str):
        self._client = client
        self._conversation_id = conversation_id
        self._cached_events: list[Event] = []
        self._cached_event_ids: set[str] = set()
        self._lock = threading.RLock()
        # Initial fetch to sync existing events
        self._do_full_sync()

    def _fetch_all_events(self) -> list[Event]:
        """Fetch every event of this conversation from the REST API."""
        events: list[Event] = []
        page_id = None

        while True:
            params = {"limit": 100}
            if page_id:
                params["page_id"] = page_id

            resp = _send_request(
                self._client,
                "GET",
                f"/api/conversations/{self._conversation_id}/events/search",
                params=params,
            )
            data = resp.json()

            events.extend([Event.model_validate(item) for item in data["items"]])

            if not data.get("next_page_id"):
                break
            page_id = data["next_page_id"]

        return events

    def sync(self) -> int:
        """Download all conversation events from the agent server.

        The WebSocket stream is best effort: events can be missed when the
        socket is not subscribed yet (e.g. the initial user message) or when it
        drops mid-run. This method fetches the complete event log through the
        REST API instead, without depending on the WebSocket, and replaces the
        local cache with it.

        Call it after a run (or whenever the stream may have missed events) to
        make the local event list authoritative. Returns the number of events
        currently cached.
        """
        events = self._fetch_all_events()
        with self._lock:
            self._cached_events = events
            self._cached_event_ids = {e.id for e in events}
        logger.debug(f"Synced {len(events)} events for {self._conversation_id}")
        return len(events)

    def _do_full_sync(self) -> None:
        """Perform a full sync with the remote API (see :meth:`sync`)."""
        logger.debug(f"Performing full sync for conversation {self._conversation_id}")
        self.sync()
        logger.debug(f"Full sync completed, {len(self)} events cached")

    def reconcile(self) -> int:
        """Reconcile local cache with server by fetching and merging events.

        This method fetches all events from the server and merges them with
        the local cache, deduplicating by event ID. This ensures no events
        are missed due to race conditions between REST sync and WebSocket
        subscription.

        Returns:
            Number of new events added during reconciliation.
        """
        logger.debug(
            f"Performing reconciliation sync for conversation {self._conversation_id}"
        )

        try:
            events = self._fetch_all_events()
        except Exception as e:
            logger.warning(f"Failed to fetch events during reconciliation: {e}")
            return 0

        # Merge events into cache, acquiring lock once for all events
        added_count = 0
        with self._lock:
            for event in events:
                if event.id not in self._cached_event_ids:
                    self._add_event_unsafe(event)
                    added_count += 1

        logger.debug(
            f"Reconciliation completed, {added_count} new events added "
            f"(total: {len(self._cached_events)})"
        )
        return added_count

    def _add_event_unsafe(self, event: Event) -> None:
        """Add event to cache without acquiring lock (caller must hold lock)."""
        # Use bisect with key function for O(log N) insertion
        # This ensures events are always ordered correctly even if
        # WebSocket delivers them out of order
        insert_pos = bisect.bisect_right(
            self._cached_events, event.timestamp, key=lambda e: e.timestamp
        )
        self._cached_events.insert(insert_pos, event)
        self._cached_event_ids.add(event.id)
        logger.debug(f"Added event {event.id} to local cache at position {insert_pos}")

    def add_event(self, event: Event) -> None:
        """Add a new event to the local cache (called by WebSocket callback)."""
        with self._lock:
            # Check if event already exists to avoid duplicates
            if event.id not in self._cached_event_ids:
                self._add_event_unsafe(event)

    def append(self, event: Event) -> None:
        """Add a new event to the list (for compatibility with EventLog interface)."""
        self.add_event(event)

    def create_default_callback(self) -> ConversationCallbackType:
        """Create a default callback that adds events to this list."""

        def callback(event: Event) -> None:
            self.add_event(event)

        return callback

    def __len__(self) -> int:
        return len(self._cached_events)

    @overload
    def __getitem__(self, index: int) -> Event: ...

    @overload
    def __getitem__(self, index: slice) -> list[Event]: ...

    def __getitem__(self, index: SupportsIndex | slice) -> Event | list[Event]:
        with self._lock:
            return self._cached_events[index]

    def __iter__(self):
        with self._lock:
            return iter(self._cached_events)


class RemoteState(ConversationStateProtocol):
    """A state-like interface for accessing remote conversation state."""

    _client: httpx.Client
    _conversation_id: str
    _events: RemoteEventsList
    _cached_state: dict | None
    _lock: threading.RLock

    def __init__(self, client: httpx.Client, conversation_id: str):
        self._client = client
        self._conversation_id = conversation_id
        self._events = RemoteEventsList(client, conversation_id)

        # Cache for state information to avoid REST calls
        self._cached_state = None
        self._lock = threading.RLock()

    def _get_conversation_info(self) -> dict:
        """Fetch the latest conversation info from the remote API."""
        with self._lock:
            # Return cached state if available
            if self._cached_state is not None:
                return self._cached_state

            # Fallback to REST API if no cached state
            resp = _send_request(
                self._client, "GET", f"/api/conversations/{self._conversation_id}"
            )
            state = resp.json()
            self._cached_state = state
            return state

    def update_state_from_event(self, event: ConversationStateUpdateEvent) -> None:
        """Update cached state from a ConversationStateUpdateEvent."""
        with self._lock:
            # Handle full state snapshot
            if event.key == FULL_STATE_KEY:
                # Update cached state with the full snapshot
                if self._cached_state is None:
                    self._cached_state = {}
                self._cached_state.update(event.value)
            else:
                # Handle individual field updates
                if self._cached_state is None:
                    self._cached_state = {}
                self._cached_state[event.key] = event.value

    def create_state_update_callback(self) -> ConversationCallbackType:
        """Create a callback that updates state from ConversationStateUpdateEvent."""

        def callback(event: Event) -> None:
            if isinstance(event, ConversationStateUpdateEvent):
                self.update_state_from_event(event)

        return callback

    @property
    def events(self) -> RemoteEventsList:
        """Access to the events list."""
        return self._events

    @property
    def id(self) -> ConversationID:
        """The conversation ID."""
        return uuid.UUID(self._conversation_id)

    @property
    def execution_status(self) -> ConversationExecutionStatus:
        """The current conversation execution status."""
        info = self._get_conversation_info()
        status_str = info.get("execution_status")
        if status_str is None:
            raise RuntimeError(
                "execution_status missing in conversation info: " + str(info)
            )
        return ConversationExecutionStatus(status_str)

    @execution_status.setter
    def execution_status(self, value: ConversationExecutionStatus) -> None:
        """Set execution status is No-OP for RemoteConversation.

        # For remote conversations, execution status is managed server-side
        # This setter is provided for test compatibility but doesn't actually change remote state  # noqa: E501
        """  # noqa: E501
        raise NotImplementedError(
            f"Setting execution_status on RemoteState has no effect. "
            f"Remote execution status is managed server-side. Attempted to set: {value}"
        )

    @property
    def confirmation_policy(self) -> ConfirmationPolicyBase:
        """The confirmation policy."""
        info = self._get_conversation_info()
        policy_data = info.get("confirmation_policy")
        if policy_data is None:
            raise RuntimeError(
                "confirmation_policy missing in conversation info: " + str(info)
            )
        return ConfirmationPolicyBase.model_validate(policy_data)

    @property
    def security_analyzer(self) -> SecurityAnalyzerBase | None:
        """The security analyzer."""
        info = self._get_conversation_info()
        analyzer_data = info.get("security_analyzer")
        if analyzer_data:
            return SecurityAnalyzerBase.model_validate(analyzer_data)

        return None

    @property
    def activated_knowledge_skills(self) -> list[str]:
        """List of activated knowledge skills."""
        info = self._get_conversation_info()
        return info.get("activated_knowledge_skills", [])

    @property
    def agent(self):
        """The agent configuration (fetched from remote)."""
        info = self._get_conversation_info()
        agent_data = info.get("agent")
        if agent_data is None:
            raise RuntimeError("agent missing in conversation info: " + str(info))
        return AgentBase.model_validate(agent_data)

    @property
    def workspace(self):
        """The working directory (fetched from remote)."""
        info = self._get_conversation_info()
        workspace = info.get("workspace")
        if workspace is None:
            raise RuntimeError("workspace missing in conversation info: " + str(info))
        return workspace

    @property
    def persistence_dir(self):
        """The persistence directory (fetched from remote)."""
        info = self._get_conversation_info()
        persistence_dir = info.get("persistence_dir")
        if persistence_dir is None:
            raise RuntimeError(
                "persistence_dir missing in conversation info: " + str(info)
            )
        return persistence_dir

    @property
    def stats(self) -> ConversationStats:
        """Get conversation stats (fetched from remote)."""
        info = self._get_conversation_info()
        stats_data = info.get("stats", {})
        return ConversationStats.model_validate(stats_data)

    def model_dump(self, **_kwargs):
        """Get a dictionary representation of the remote state."""
        info = self._get_conversation_info()
        return info

    def model_dump_json(self, **kwargs):
        """Get a JSON representation of the remote state."""
        return json.dumps(self.model_dump(**kwargs))

    # Context manager methods for compatibility with ConversationState
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class RemoteConversation(BaseConversation):
    _id: uuid.UUID
    _state: "RemoteState"
    _visualizer: ConversationVisualizerBase | None
    _ws_client: "WebSocketCallbackClient | None"
    agent: AgentBase
    _callbacks: list[ConversationCallbackType]
    max_iteration_per_run: int
    workspace: RemoteWorkspace
    _client: httpx.Client
    _hook_processor: HookEventProcessor | None
    _cleanup_initiated: bool
    _terminal_status_queue: Queue[str]  # Thread-safe queue for terminal status from WS

    def __init__(
        self,
        agent: AgentBase,
        workspace: RemoteWorkspace,
        conversation_id: ConversationID | None = None,
        callbacks: list[ConversationCallbackType] | None = None,
        max_iteration_per_run: int = 500,
        stuck_detection: bool = True,
        stuck_detection_thresholds: (
            StuckDetectionThresholds | Mapping[str, int] | None
        ) = None,
        hook_config: HookConfig | None = None,
        visualizer: (
            type[ConversationVisualizerBase] | ConversationVisualizerBase | None
        ) = DefaultConversationVisualizer,
        secrets: Mapping[str, SecretValue] | None = None,
        enable_websocket: bool = True,
        **_: object,
    ) -> None:
        """Remote conversation proxy that talks to an agent server.

        Args:
            agent: Agent configuration (will be sent to the server)
            workspace: The working directory for agent operations and tool execution.
            conversation_id: Optional existing conversation id to attach to
            callbacks: Optional callbacks to receive events (not yet streamed)
            max_iteration_per_run: Max iterations configured on server
            stuck_detection: Whether to enable stuck detection on server
            stuck_detection_thresholds: Optional configuration for stuck detection
                      thresholds. Can be a StuckDetectionThresholds instance or
                      a dict with keys: 'action_observation', 'action_error',
                      'monologue', 'alternating_pattern'. Values are integers
                      representing the number of repetitions before triggering.
            hook_config: Optional hook configuration for session hooks
            visualizer: Visualization configuration. Can be:
                       - ConversationVisualizerBase subclass: Class to instantiate
                         (default: ConversationVisualizer)
                       - ConversationVisualizerBase instance: Use custom visualizer
                       - None: No visualization
            secrets: Optional secrets to initialize the conversation with
            enable_websocket: Whether to stream events over a WebSocket. When
                       False, the local event list is only refreshed by
                       :meth:`RemoteConversation.sync` (REST API) -- useful when
                       the WebSocket stream cannot be relied upon.
        """
        super().__init__()  # Initialize base class with span tracking
        self.agent = agent
        self._callbacks = callbacks or []
        self.max_iteration_per_run = max_iteration_per_run
        self.workspace = workspace
        self._client = workspace.client
        self._hook_processor = None
        self._cleanup_initiated = False
        self._terminal_status_queue: Queue[str] = Queue()

        should_create = conversation_id is None
        if conversation_id is not None:
            # Try to attach to existing conversation
            resp = _send_request(
                self._client,
                "GET",
                f"/api/conversations/{conversation_id}",
                acceptable_status_codes={404},
            )
            if resp.status_code == 404:
                # Conversation doesn't exist, we'll create it
                should_create = True
            else:
                # Conversation exists, use the provided ID
                self._id = conversation_id

        if should_create:
            # Import here to avoid circular imports
            from openhands.sdk.tool.registry import get_tool_module_qualnames

            tool_qualnames = get_tool_module_qualnames()
            logger.debug(f"Sending tool_module_qualnames to server: {tool_qualnames}")
            payload = {
                "agent": agent.model_dump(
                    mode="json", context={"expose_secrets": True}
                ),
                "initial_message": None,
                "max_iterations": max_iteration_per_run,
                "stuck_detection": stuck_detection,
                # We need to convert RemoteWorkspace to LocalWorkspace for the server
                "workspace": LocalWorkspace(
                    working_dir=self.workspace.working_dir
                ).model_dump(),
                # Include tool module qualnames for dynamic registration on server
                "tool_module_qualnames": tool_qualnames,
            }
            if stuck_detection_thresholds is not None:
                # Convert to StuckDetectionThresholds if dict, then serialize
                if isinstance(stuck_detection_thresholds, Mapping):
                    threshold_config = StuckDetectionThresholds(
                        **stuck_detection_thresholds
                    )
                else:
                    threshold_config = stuck_detection_thresholds
                payload["stuck_detection_thresholds"] = threshold_config.model_dump()
            # Include conversation_id if provided (for creating with specific ID)
            if conversation_id is not None:
                payload["conversation_id"] = str(conversation_id)
            resp = _send_request(
                self._client, "POST", "/api/conversations", json=payload
            )
            data = resp.json()
            # Expect a ConversationInfo
            cid = data.get("id") or data.get("conversation_id")
            if not cid:
                raise RuntimeError(
                    "Invalid response from server: missing conversation id"
                )
            self._id = uuid.UUID(cid)

        # Initialize the remote state
        self._state = RemoteState(self._client, str(self._id))

        # Add default callback to maintain local event state
        default_callback = self._state.events.create_default_callback()
        self._callbacks.append(default_callback)

        # Add callback to update state from websocket events
        state_update_callback = self._state.create_state_update_callback()
        self._callbacks.append(state_update_callback)

        # Add callback to handle LLM completion logs
        # Register callback if any LLM has log_completions enabled
        if any(llm.log_completions for llm in agent.get_all_llms()):
            llm_log_callback = self._create_llm_completion_log_callback()
            self._callbacks.append(llm_log_callback)

        # Handle visualization configuration
        if isinstance(visualizer, ConversationVisualizerBase):
            # Use custom visualizer instance
            self._visualizer = visualizer
            # Initialize the visualizer with conversation state
            self._visualizer.initialize(self._state)
            self._callbacks.append(self._visualizer.on_event)
        elif isinstance(visualizer, type) and issubclass(
            visualizer, ConversationVisualizerBase
        ):
            # Instantiate the visualizer class with appropriate parameters
            self._visualizer = visualizer()
            # Initialize with state
            self._visualizer.initialize(self._state)
            self._callbacks.append(self._visualizer.on_event)
        else:
            # No visualization (visualizer is None)
            self._visualizer = None

        # Add a callback that signals when run completes via WebSocket
        # This ensures we wait for all events to be delivered before run() returns
        def run_complete_callback(event: Event) -> None:
            if isinstance(event, ConversationStateUpdateEvent):
                if event.key == "execution_status":
                    try:
                        status = ConversationExecutionStatus(event.value)
                        if status.is_terminal():
                            self._terminal_status_queue.put(event.value)
                    except ValueError:
                        pass  # Unknown status value, ignore

        # Compose all callbacks into a single callback
        all_callbacks = self._callbacks + [run_complete_callback]
        composed_callback = BaseConversation.compose_callbacks(all_callbacks)

        # Initialize WebSocket client for callbacks unless the caller opted out
        # of WebSocket event streaming (in which case sync() is the only way to
        # update the local event list).
        if enable_websocket:
            self._ws_client = WebSocketCallbackClient(
                host=self.workspace.host,
                conversation_id=str(self._id),
                callback=composed_callback,
                api_key=self.workspace.api_key,
                on_reconnect=self._on_ws_reconnect,
            )
            self._ws_client.start()

            # Wait for WebSocket subscription to complete before allowing
            # operations. This ensures events emitted during send_message()
            # are not missed. The server sends a ConversationStateUpdateEvent
            # after subscription.
            ws_timeout = 30.0
            if not self._ws_client.wait_until_ready(timeout=ws_timeout):
                failure_reason = self._ws_client.failure_reason
                try:
                    self._ws_client.stop()
                except Exception:
                    pass
                finally:
                    self._ws_client = None
                raise WebSocketConnectionError(
                    conversation_id=self._id,
                    timeout=ws_timeout,
                    message=failure_reason,
                )

            # Reconcile events after WebSocket is ready to catch any events
            # emitted between the initial REST sync and the subscription.
            self._state.events.reconcile()
        else:
            self._ws_client = None

        # Initialize secrets if provided
        if secrets:
            # Convert dict[str, str] to dict[str, SecretValue]
            secret_values: dict[str, SecretValue] = {k: v for k, v in secrets.items()}
            self.update_secrets(secret_values)

        self._start_observability_span(str(self._id))
        if hook_config is not None:
            unsupported = (
                HookEventType.PRE_TOOL_USE,
                HookEventType.POST_TOOL_USE,
                HookEventType.USER_PROMPT_SUBMIT,
                HookEventType.STOP,
            )
            if any(hook_config.has_hooks_for_event(t) for t in unsupported):
                logger.warning(
                    "RemoteConversation only supports SessionStart/SessionEnd hooks; "
                    "other hook types will not be enforced."
                )
            hook_manager = HookManager(
                config=hook_config,
                working_dir=os.getcwd(),
                session_id=str(self._id),
            )
            self._hook_processor = HookEventProcessor(hook_manager=hook_manager)
            self._hook_processor.run_session_start()

    def _create_llm_completion_log_callback(self) -> ConversationCallbackType:
        """Create a callback that writes LLM completion logs to client filesystem."""

        def callback(event: Event) -> None:
            if not isinstance(event, LLMCompletionLogEvent):
                return

            # Find the LLM with matching usage_id
            target_llm = None
            for llm in self.agent.get_all_llms():
                if llm.usage_id == event.usage_id:
                    target_llm = llm
                    break

            if not target_llm or not target_llm.log_completions:
                logger.debug(
                    f"No LLM with log_completions enabled found "
                    f"for usage_id={event.usage_id}"
                )
                return

            try:
                log_dir = target_llm.log_completions_folder
                os.makedirs(log_dir, exist_ok=True)
                log_path = os.path.join(log_dir, event.filename)
                with open(log_path, "w") as f:
                    f.write(event.log_data)
                logger.debug(f"Wrote LLM completion log to {log_path}")
            except Exception as e:
                logger.warning(f"Failed to write LLM completion log: {e}")

        return callback

    @property
    def id(self) -> ConversationID:
        return self._id

    @property
    def state(self) -> RemoteState:
        """Access to remote conversation state."""
        return self._state

    @property
    def conversation_stats(self):
        return self._state.stats

    @property
    def stuck_detector(self):
        """Stuck detector for compatibility.
        Not implemented for remote conversations."""
        raise NotImplementedError(
            "For remote conversations, stuck detection is not available"
            " since it would be handled server-side."
        )

    @observe(name="conversation.send_message")
    def send_message(self, message: str | Message, sender: str | None = None) -> None:
        if isinstance(message, str):
            message = Message(role="user", content=[TextContent(text=message)])
        assert message.role == "user", (
            "Only user messages are allowed to be sent to the agent."
        )
        payload = {
            "role": message.role,
            "content": [c.model_dump() for c in message.content],
            "run": False,  # Mirror local semantics; explicit run() must be called
        }
        if sender is not None:
            payload["sender"] = sender
        _send_request(
            self._client, "POST", f"/api/conversations/{self._id}/events", json=payload
        )

    @observe(name="conversation.run")
    def run(
        self,
        blocking: bool = True,
        poll_interval: float = 1.0,
        timeout: float = 3600.0,
    ) -> None:
        """Trigger a run on the server.

        Args:
            blocking: If True (default), wait for the run to complete by polling
                the server. If False, return immediately after triggering the run.
            poll_interval: Time in seconds between status polls (only used when
                blocking=True). Default is 1.0 second.
            timeout: Maximum time in seconds to wait for the run to complete
                (only used when blocking=True). Default is 3600 seconds.

        Raises:
            ConversationRunError: If the run fails or times out.
        """
        # Drain any stale terminal status events from previous runs.
        # This prevents stale events from causing early returns.
        while True:
            try:
                self._terminal_status_queue.get_nowait()
            except Empty:
                break

        # Trigger a run on the server using the dedicated run endpoint.
        # Let the server tell us if it's already running (409), avoiding an extra GET.
        try:
            resp = _send_request(
                self._client,
                "POST",
                f"/api/conversations/{self._id}/run",
                acceptable_status_codes={200, 201, 204, 409},
                timeout=30,  # Short timeout for trigger request
            )
        except Exception as e:  # httpx errors already logged by _send_request
            # Surface conversation id to help resuming
            raise ConversationRunError(self._id, e) from e

        if resp.status_code == 409:
            logger.info("Conversation is already running; skipping run trigger")
        else:
            logger.info(f"run() triggered successfully: {resp}")

        if blocking:
            self._wait_for_run_completion(poll_interval, timeout)
            # The WebSocket event stream is best effort (it can lose events
            # while the client is still subscribing or if the socket drops), so
            # refresh the local history from the authoritative REST event store
            # before returning. This keeps callers that dump the conversation
            # (e.g. benchmarks) from observing a truncated history.
            try:
                self.sync()
            except Exception:
                logger.warning(
                    "Failed to sync conversation events after run", exc_info=True
                )

    def _on_ws_reconnect(self) -> None:
        """Reconcile events and cached state after the WebSocket reconnects.

        Events published while the socket was disconnected are only available
        through the REST API, so merge them back into the local event list and
        force the cached conversation state to be refetched from the server.
        """
        self._state.events.reconcile()
        with self._state._lock:
            self._state._cached_state = None

    def sync(self) -> int:
        """Download all conversation events and state from the agent server.

        Unlike the WebSocket stream this only uses the REST API, so it is not
        affected by missed events (e.g. the initial user message when the
        socket was not yet subscribed, or events produced while the socket was
        disconnected). The local event list is replaced with the server's full
        event log and the cached conversation state is invalidated so it is
        refetched on next access.

        Call it after a run, or from a polling loop when WebSocket event
        streaming is disabled (``enable_websocket=False``).

        Returns:
            The number of events in the conversation after the sync.
        """
        count: int = self._state.events.sync()
        with self._state._lock:
            # Force the state (status, stats, token usages) to be refetched from
            # the REST API instead of the stale streamed snapshot.
            self._state._cached_state = None
        return count

    def _wait_for_run_completion(
        self,
        poll_interval: float = 1.0,
        timeout: float = 1800.0,
    ) -> None:
        """Wait for the conversation run to complete.

        This method waits for the run to complete by listening for the terminal
        status event via WebSocket. This ensures all events are delivered before
        returning, avoiding the race condition where polling sees "finished"
        status before WebSocket delivers the final events.

        As a fallback, it also polls the server periodically. If the WebSocket
        is delayed or disconnected, we return after multiple consecutive polls
        show a terminal status, and reconcile events to catch any that were
        missed via WebSocket.

        Args:
            poll_interval: Time in seconds between status polls (fallback).
            timeout: Maximum time in seconds to wait.

        Raises:
            ConversationRunError: If the run fails, the conversation disappears,
                or the wait times out. Transient network errors, 429s, and 5xx
                responses are retried until timeout.
        """
        start_time = time.monotonic()
        consecutive_terminal_polls = 0
        # Return after this many consecutive terminal polls (fallback for WS issues).
        # We use 3 polls to balance latency vs reliability:
        # - 1 poll could be a transient state during shutdown
        # - 2 polls might still catch a race condition
        # - 3 polls (with default 1s interval = 3s total) provides high confidence
        #   that the run is truly complete while keeping fallback latency reasonable
        TERMINAL_POLL_THRESHOLD = 3

        while True:
            elapsed = time.monotonic() - start_time
            if elapsed > timeout:
                raise ConversationRunError(
                    self._id,
                    TimeoutError(
                        f"Run timed out after {timeout} seconds. "
                        "The conversation may still be running on the server."
                    ),
                )

            # Wait for either:
            # 1. WebSocket delivers terminal status event (preferred)
            # 2. Poll interval expires (fallback - check status via REST)
            try:
                ws_status = self._terminal_status_queue.get(timeout=poll_interval)
                # Handle ERROR/STUCK states - raises ConversationRunError
                self._handle_conversation_status(ws_status)

                logger.info(
                    "Run completed via WebSocket notification "
                    "(status: %s, elapsed: %.1fs)",
                    ws_status,
                    elapsed,
                )
                return
            except Empty:
                pass  # Queue.get() timed out, fall through to REST polling

            # Poll the server for status as a health check and fallback.
            # This catches ERROR/STUCK states that need immediate attention,
            # and provides a fallback if WebSocket is delayed/disconnected.
            try:
                status = self._poll_status_once()
            except Exception as exc:
                self._handle_poll_exception(exc)
                consecutive_terminal_polls = 0  # Reset on error
            else:
                # Raises ConversationRunError for ERROR/STUCK states
                self._handle_conversation_status(status)

                # Track consecutive terminal polls as a fallback for WS issues.
                # If WebSocket is delayed/disconnected, we return after multiple
                # consecutive polls confirm the terminal status.
                if status and ConversationExecutionStatus(status).is_terminal():
                    consecutive_terminal_polls += 1
                    if consecutive_terminal_polls >= TERMINAL_POLL_THRESHOLD:
                        logger.info(
                            "Run completed via REST fallback after %d consecutive "
                            "terminal polls (status: %s, elapsed: %.1fs). "
                            "Reconciling events...",
                            consecutive_terminal_polls,
                            status,
                            elapsed,
                        )
                        # Reconcile events to catch any that were missed via WS.
                        # This is only called in the fallback path, so it doesn't
                        # add overhead in the common case where WS works.
                        self._state.events.reconcile()
                        return
                else:
                    consecutive_terminal_polls = 0

    def _poll_status_once(self) -> str | None:
        """Fetch the current execution status from the remote conversation."""
        resp = _send_request(
            self._client,
            "GET",
            f"/api/conversations/{self._id}",
            timeout=30,
        )
        info = resp.json()
        return info.get("execution_status")

    def _handle_conversation_status(self, status: str | None) -> bool:
        """Handle non-running statuses; return True if the run is complete."""
        if status == ConversationExecutionStatus.RUNNING.value:
            return False
        if status == ConversationExecutionStatus.ERROR.value:
            detail = self._get_last_error_detail()
            raise ConversationRunError(
                self._id,
                RuntimeError(detail or "Remote conversation ended with error"),
            )
        if status == ConversationExecutionStatus.STUCK.value:
            raise ConversationRunError(
                self._id,
                RuntimeError("Remote conversation got stuck"),
            )
        return True

    def _handle_poll_exception(self, exc: Exception) -> None:
        """Classify polling exceptions into retryable vs terminal failures."""
        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
            reason = exc.response.reason_phrase
            if status_code == 404:
                raise ConversationRunError(
                    self._id,
                    RuntimeError(
                        "Remote conversation not found (404). "
                        "The runtime may have been deleted."
                    ),
                ) from exc
            if 400 <= status_code < 500 and status_code != 429:
                raise ConversationRunError(
                    self._id,
                    RuntimeError(f"Polling failed with HTTP {status_code} {reason}"),
                ) from exc
            logger.warning(
                "Error polling status (will retry): HTTP %d %s",
                status_code,
                reason,
            )
            return
        if isinstance(exc, httpx.RequestError):
            logger.warning(f"Error polling status (will retry): {exc}")
            return
        raise ConversationRunError(self._id, exc) from exc

    def _get_last_error_detail(self) -> str | None:
        """Return the most recent ConversationErrorEvent detail, if available."""
        events = self._state.events
        for idx in range(len(events) - 1, -1, -1):
            event = events[idx]
            if isinstance(event, ConversationErrorEvent):
                detail = event.detail.strip()
                code = event.code.strip()
                if detail and code:
                    return f"{code}: {detail}"
                return detail or code or None

    def set_confirmation_policy(self, policy: ConfirmationPolicyBase) -> None:
        payload = {"policy": policy.model_dump()}
        _send_request(
            self._client,
            "POST",
            f"/api/conversations/{self._id}/confirmation_policy",
            json=payload,
        )

    def set_security_analyzer(self, analyzer: SecurityAnalyzerBase | None) -> None:
        """Set the security analyzer for the remote conversation."""
        payload = {"security_analyzer": analyzer.model_dump() if analyzer else analyzer}
        _send_request(
            self._client,
            "POST",
            f"/api/conversations/{self._id}/security_analyzer",
            json=payload,
        )

    def reject_pending_actions(self, reason: str = "User rejected the action") -> None:
        # Equivalent to rejecting confirmation: pause
        _send_request(
            self._client,
            "POST",
            f"/api/conversations/{self._id}/events/respond_to_confirmation",
            json={"accept": False, "reason": reason},
        )

    def pause(self) -> None:
        _send_request(self._client, "POST", f"/api/conversations/{self._id}/pause")

    def update_secrets(self, secrets: Mapping[str, SecretValue]) -> None:
        # Convert SecretValue to strings for JSON serialization
        # SecretValue can be str or callable, we need to handle both
        serializable_secrets = {}
        for key, value in secrets.items():
            if callable(value):
                # If it's a callable, call it to get the actual secret
                serializable_secrets[key] = value()
            else:
                # If it's already a string, use it directly
                serializable_secrets[key] = value

        payload = {"secrets": serializable_secrets}
        _send_request(
            self._client, "POST", f"/api/conversations/{self._id}/secrets", json=payload
        )

    def ask_agent(self, question: str) -> str:
        """Ask the agent a simple, stateless question and get a direct LLM response.

        This bypasses the normal conversation flow and does **not** modify, persist,
        or become part of the conversation state. The request is not remembered by
        the main agent, no events are recorded, and execution status is untouched.
        It is also thread-safe and may be called while `conversation.run()` is
        executing in another thread.

        Args:
            question: A simple string question to ask the agent

        Returns:
            A string response from the agent
        """
        # For remote conversations, delegate to the server endpoint
        payload = {"question": question}

        resp = _send_request(
            self._client,
            "POST",
            f"/api/conversations/{self._id}/ask_agent",
            json=payload,
        )
        data = resp.json()
        return data["response"]

    @observe(name="conversation.generate_title", ignore_inputs=["llm"])
    def generate_title(self, llm: LLM | None = None, max_length: int = 50) -> str:
        """Generate a title for the conversation based on the first user message.

        Args:
            llm: Optional LLM to use for title generation. If provided, its usage_id
                 will be sent to the server. If not provided, uses the agent's LLM.
            max_length: Maximum length of the generated title.

        Returns:
            A generated title for the conversation.
        """
        # For remote conversations, delegate to the server endpoint
        payload = {
            "max_length": max_length,
            "llm": llm.model_dump(mode="json", context={"expose_secrets": True})
            if llm
            else None,
        }

        resp = _send_request(
            self._client,
            "POST",
            f"/api/conversations/{self._id}/generate_title",
            json=payload,
        )
        data = resp.json()
        return data["title"]

    def condense(self) -> None:
        """Force condensation of the conversation history.

        This method sends a condensation request to the remote agent server.
        The server will use the existing condensation request pattern to trigger
        condensation if a condenser is configured and handles condensation requests.

        The condensation will be applied on the server side and will modify the
        conversation state by adding a condensation event to the history.

        Raises:
            HTTPError: If the server returns an error (e.g., no condenser configured).
        """
        _send_request(self._client, "POST", f"/api/conversations/{self._id}/condense")

    def close(self) -> None:
        """Close the conversation and clean up resources.

        Note: We don't close self._client here because it's shared with the workspace.
        The workspace owns the client and will close it during its own cleanup.
        Closing it here would prevent the workspace from making cleanup API calls.
        """
        if self._cleanup_initiated:
            return
        self._cleanup_initiated = True
        if self._hook_processor is not None:
            self._hook_processor.run_session_end()
        try:
            # Stop WebSocket client if it exists
            if self._ws_client:
                self._ws_client.stop()
                self._ws_client = None
        except Exception:
            pass

        self._end_observability_span()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
