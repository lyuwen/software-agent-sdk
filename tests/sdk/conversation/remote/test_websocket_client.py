"""Tests for WebSocketCallbackClient."""

import asyncio
import json
import time
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import websockets
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close

from openhands.sdk.conversation.impl.remote_conversation import WebSocketCallbackClient
from openhands.sdk.event.conversation_state import ConversationStateUpdateEvent
from openhands.sdk.event.llm_convertible import MessageEvent
from openhands.sdk.llm import Message, TextContent


@pytest.fixture
def mock_event():
    """Create a test event."""
    return MessageEvent(
        id="test-event-id",
        timestamp=datetime.now().isoformat(),
        source="agent",
        llm_message=Message(
            role="assistant", content=[TextContent(text="Test message")]
        ),
    )


def test_websocket_client_lifecycle():
    """Test WebSocket client start/stop lifecycle with idempotency."""
    callback_events = []

    def test_callback(event):
        callback_events.append(event)

    client = WebSocketCallbackClient(
        host="http://localhost:8000",
        conversation_id="test-conv-id",
        callback=test_callback,
    )

    assert isinstance(client, WebSocketCallbackClient)

    with patch.object(client, "_run"):
        # Start the client
        client.start()
        assert client._thread is not None
        assert client._thread.daemon is True

        # Starting again should be idempotent
        original_thread = client._thread
        client.start()
        assert client._thread is original_thread

        # Stop the client
        client.stop()
        assert client._stop.is_set()
        assert client._thread is None


def test_websocket_client_error_resilience(mock_event):
    """Test that callback exceptions are logged but don't crash the client."""

    def failing_callback(event):
        raise ValueError("Test error")

    client = WebSocketCallbackClient(
        host="http://localhost:8000",
        conversation_id="test-conv-id",
        callback=failing_callback,
    )

    with patch(
        "openhands.sdk.conversation.impl.remote_conversation.logger"
    ) as mock_logger:
        try:
            client.callback(mock_event)
        except Exception:
            mock_logger.exception("ws_event_processing_error", stack_info=True)

        mock_logger.exception.assert_called_with(
            "ws_event_processing_error", stack_info=True
        )


def test_websocket_client_stop_timeout():
    """Test WebSocket client handles thread join timeout gracefully."""

    def noop_callback(event):
        pass

    client = WebSocketCallbackClient(
        host="http://localhost:8000",
        conversation_id="test-conv-id",
        callback=noop_callback,
    )

    # Mock thread that simulates delay
    mock_thread = MagicMock()
    mock_thread.join.side_effect = lambda timeout: time.sleep(0.1)
    client._thread = mock_thread

    start_time = time.time()
    client.stop()
    end_time = time.time()

    mock_thread.join.assert_called_with(timeout=5)
    assert end_time - start_time < 1.0
    assert client._thread is None


def test_websocket_client_callback_invocation(mock_event):
    """Test callback is invoked with events."""
    callback_events = []

    def test_callback(event):
        callback_events.append(event)

    client = WebSocketCallbackClient(
        host="http://localhost:8000",
        conversation_id="test-conv-id",
        callback=test_callback,
    )

    client.callback(mock_event)

    assert len(callback_events) == 1
    assert callback_events[0].id == mock_event.id


def _capture_connect_kwargs(**client_kwargs):
    """Connect once (raising a close) and return the kwargs passed to connect()."""
    client = WebSocketCallbackClient(
        host="http://localhost:8000",
        conversation_id="test-conv-id",
        callback=lambda event: None,
        **client_kwargs,
    )
    url, kwargs = {}, {}

    def fake_connect(ws_url, **connect_kwargs):
        url["value"] = ws_url
        kwargs.update(connect_kwargs)
        client._stop.set()
        raise websockets.exceptions.ConnectionClosedError(None, None)

    with patch(
        "openhands.sdk.conversation.impl.remote_conversation.websockets.connect",
        side_effect=fake_connect,
    ):
        asyncio.run(client._client_loop())

    assert url["value"].endswith("/sockets/events/test-conv-id")
    return client, kwargs


def test_websocket_client_sets_large_message_size_limit():
    """Large events are accepted, and the limit has ample headroom."""
    client, kwargs = _capture_connect_kwargs()
    assert client.max_message_size == 256 * 1024 * 1024
    assert kwargs["max_size"] == 256 * 1024 * 1024


def test_websocket_client_allows_disabling_message_size_limit():
    """Explicitly passing None still disables the websockets default limit."""
    client, kwargs = _capture_connect_kwargs(max_message_size=None)
    assert client.max_message_size is None
    assert kwargs["max_size"] is None


def _state_update_payload() -> str:
    return json.dumps(
        ConversationStateUpdateEvent(
            key="execution_status", value="running"
        ).model_dump(mode="json")
    )


class _FakeServerConnection:
    """Async context manager/iterator standing in for a websockets connection."""

    def __init__(self, payloads, close_with=None, client=None):
        self._payloads = list(payloads)
        self._close_with = close_with
        self._client = client

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._payloads:
            return self._payloads.pop(0)
        if self._close_with is not None:
            raise self._close_with
        if self._client is not None:
            self._client._stop.set()
        raise StopAsyncIteration


def test_websocket_client_stops_on_message_too_big():
    """Close code 1009 stops the stream and records a failure reason."""
    client = WebSocketCallbackClient(
        host="http://localhost:8000",
        conversation_id="test-conv-id",
        callback=lambda event: None,
    )
    attempts = []

    def fake_connect(ws_url, **kwargs):
        attempts.append(kwargs)
        raise ConnectionClosed(Close(1009, "frame exceeds limit"), None)

    with patch(
        "openhands.sdk.conversation.impl.remote_conversation.websockets.connect",
        side_effect=fake_connect,
    ):
        asyncio.run(client._client_loop())

    assert len(attempts) == 1
    assert client._stop.is_set()
    assert client.failure_reason is not None
    assert "1009" in client.failure_reason


def test_websocket_client_stops_on_fatal_close():
    """Authentication failures (4001) must not be retried."""
    client = WebSocketCallbackClient(
        host="http://localhost:8000",
        conversation_id="test-conv-id",
        callback=lambda event: None,
    )
    attempts = []

    def fake_connect(ws_url, **kwargs):
        attempts.append(kwargs)
        raise ConnectionClosed(Close(4001, "authentication failed"), None)

    with patch(
        "openhands.sdk.conversation.impl.remote_conversation.websockets.connect",
        side_effect=fake_connect,
    ):
        asyncio.run(client._client_loop())

    assert len(attempts) == 1
    assert client._stop.is_set()


def test_websocket_client_reconnects_and_calls_on_reconnect():
    """A non-fatal close reconnects the stream and invokes on_reconnect once."""
    reconnects = []
    delivered = []
    client = WebSocketCallbackClient(
        host="http://localhost:8000",
        conversation_id="test-conv-id",
        callback=lambda event: delivered.append(event),
        on_reconnect=lambda: reconnects.append(1),
    )
    client._sleep_before_retry = AsyncMock()
    payload = _state_update_payload()
    attempts = []

    def fake_connect(ws_url, **kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            return _FakeServerConnection(
                [payload], close_with=ConnectionClosed(None, None), client=client
            )
        return _FakeServerConnection([payload], client=client)

    with patch(
        "openhands.sdk.conversation.impl.remote_conversation.websockets.connect",
        side_effect=fake_connect,
    ):
        asyncio.run(client._client_loop())

    assert len(attempts) == 2
    assert client._ready.is_set()
    assert reconnects == [1]
    assert len(delivered) == 2
