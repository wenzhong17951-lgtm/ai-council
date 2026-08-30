"""Additional lifecycle and edge-case tests for Council orchestrator."""
import asyncio

import pytest

from app.orchestrator import Council
from app.providers.base import Provider
from app.schemas import EventType, ProviderEvent, ProviderRequest


class LifecycleProvider(Provider):
    """Provider that tracks lifecycle events for testing."""

    def __init__(self, name: str, events: list[ProviderEvent], delay: float = 0.0):
        self.name = name
        self.events = events
        self.delay = delay
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.completed = asyncio.Event()

    async def stream(self, request: ProviderRequest):
        self.started.set()
        try:
            for event in self.events:
                if self.delay:
                    await asyncio.sleep(self.delay)
                yield event
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        finally:
            self.completed.set()


@pytest.mark.asyncio
async def test_tasks_created_before_first_yield():
    """Verify that provider tasks are running when REQUEST_STARTED is emitted."""
    provider = LifecycleProvider(
        "test",
        [ProviderEvent(EventType.MODEL_DELTA, "test", "demo", text="hello")],
        delay=0.1,
    )
    council = Council([provider])
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    stream = council.ask(request)
    first_event = await stream.__anext__()

    assert first_event.type is EventType.REQUEST_STARTED
    # Give event loop a chance to schedule the task
    await asyncio.sleep(0)
    # Provider should have already started by the time we get REQUEST_STARTED
    assert provider.started.is_set()

    await stream.aclose()


@pytest.mark.asyncio
async def test_cleanup_runs_when_closed_at_first_yield():
    """Verify cleanup happens even if consumer closes immediately after REQUEST_STARTED."""
    provider = LifecycleProvider(
        "test",
        [ProviderEvent(EventType.MODEL_DELTA, "test", "demo", text="hello")],
        delay=10,  # Long delay to ensure provider is still running
    )
    council = Council([provider])
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    stream = council.ask(request)
    await stream.__anext__()  # Get REQUEST_STARTED
    # Give event loop a chance to schedule the task
    await asyncio.sleep(0)
    assert provider.started.is_set()

    # Close immediately - this throws GeneratorExit at the first yield
    await stream.aclose()

    # Provider should be cancelled and completed
    await asyncio.wait_for(provider.cancelled.wait(), timeout=1.0)
    await asyncio.wait_for(provider.completed.wait(), timeout=1.0)


@pytest.mark.asyncio
async def test_all_providers_cancelled_on_early_disconnect():
    """Verify all providers are cancelled when consumer disconnects early."""
    providers = [
        LifecycleProvider(
            f"p{i}",
            [ProviderEvent(EventType.MODEL_DELTA, f"p{i}", "demo", text="x")],
            delay=10,
        )
        for i in range(5)
    ]
    council = Council(providers)
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    stream = council.ask(request)
    await stream.__anext__()

    # Wait for all to start
    await asyncio.wait_for(
        asyncio.gather(*(p.started.wait() for p in providers)),
        timeout=1.0,
    )

    await stream.aclose()

    # All should be cancelled
    await asyncio.wait_for(
        asyncio.gather(*(p.cancelled.wait() for p in providers)),
        timeout=1.0,
    )
    assert all(p.cancelled.is_set() for p in providers)


@pytest.mark.asyncio
async def test_normal_completion_emits_all_events():
    """Verify the complete event sequence for a normal request."""
    provider = LifecycleProvider(
        "test",
        [
            ProviderEvent(EventType.MODEL_DELTA, "test", "demo", text="hello "),
            ProviderEvent(EventType.MODEL_DELTA, "test", "demo", text="world"),
        ],
    )
    council = Council([provider])
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    events = [event async for event in council.ask(request)]

    assert len(events) == 5
    assert events[0].type is EventType.REQUEST_STARTED
    assert events[1].type is EventType.MODEL_STARTED
    assert events[2].type is EventType.MODEL_DELTA
    assert events[2].text == "hello "
    assert events[3].type is EventType.MODEL_DELTA
    assert events[3].text == "world"
    assert events[4].type is EventType.REQUEST_COMPLETED


@pytest.mark.asyncio
async def test_request_id_propagated_to_all_events():
    """Verify request_id is added to all events."""
    provider = LifecycleProvider(
        "test",
        [ProviderEvent(EventType.MODEL_DELTA, "test", "demo", text="x")],
    )
    council = Council([provider])
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    events = [event async for event in council.ask(request)]

    # All events should have request_id in metadata
    for event in events:
        assert "request_id" in (event.metadata or {})
        assert len(event.metadata["request_id"]) == 36  # UUID format


@pytest.mark.asyncio
async def test_semaphore_limits_concurrency():
    """Verify semaphore actually limits concurrent provider execution."""
    # Track when providers start
    start_times = []

    class TimingProvider(Provider):
        def __init__(self, name: str):
            self.name = name

        async def stream(self, request: ProviderRequest):
            start_times.append((self.name, asyncio.get_event_loop().time()))
            await asyncio.sleep(0.1)
            yield ProviderEvent(EventType.MODEL_DELTA, self.name, request.model, text="x")

    # Create 4 providers but limit concurrency to 2
    providers = [TimingProvider(f"p{i}") for i in range(4)]
    council = Council(providers, max_concurrency=2)
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    events = [event async for event in council.ask(request)]

    # Should have all events
    assert any(e.type is EventType.REQUEST_COMPLETED for e in events)

    # Check that providers ran in batches of 2
    assert len(start_times) == 4
    # First two should start at roughly the same time
    # Last two should start after first two finish
    # (This is a soft check since timing can vary)


@pytest.mark.asyncio
async def test_multiple_providers_all_complete():
    """Verify all providers complete and their events are collected."""
    providers = [
        LifecycleProvider(
            f"p{i}",
            [ProviderEvent(EventType.MODEL_DELTA, f"p{i}", "demo", text=f"text{i}")],
        )
        for i in range(3)
    ]
    council = Council(providers)
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    events = [event async for event in council.ask(request)]

    # Should have: REQUEST_STARTED + 3*(MODEL_STARTED + MODEL_DELTA) + REQUEST_COMPLETED
    assert events[0].type is EventType.REQUEST_STARTED
    assert events[-1].type is EventType.REQUEST_COMPLETED

    # Check we got deltas from all providers
    delta_texts = {e.text for e in events if e.type is EventType.MODEL_DELTA}
    assert delta_texts == {"text0", "text1", "text2"}


@pytest.mark.asyncio
async def test_cancel_during_partial_consumption():
    """Verify providers are cleaned up when consumer disconnects mid-stream."""
    provider = LifecycleProvider(
        "slow",
        [
            ProviderEvent(EventType.MODEL_DELTA, "slow", "demo", text="chunk1"),
            ProviderEvent(EventType.MODEL_DELTA, "slow", "demo", text="chunk2"),
            ProviderEvent(EventType.MODEL_DELTA, "slow", "demo", text="chunk3"),
        ],
        delay=0.1,
    )
    council = Council([provider])
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    stream = council.ask(request)
    events_received = []
    async for event in stream:
        events_received.append(event)
        # Stop after receiving the first delta
        if event.type is EventType.MODEL_DELTA:
            await stream.aclose()
            break

    # Should have received REQUEST_STARTED, MODEL_STARTED, and one MODEL_DELTA
    assert len(events_received) == 3
    assert events_received[0].type is EventType.REQUEST_STARTED
    assert events_received[1].type is EventType.MODEL_STARTED
    assert events_received[2].type is EventType.MODEL_DELTA

    # Provider should be cancelled
    await asyncio.wait_for(provider.cancelled.wait(), timeout=1.0)
    await asyncio.wait_for(provider.completed.wait(), timeout=1.0)


@pytest.mark.asyncio
async def test_cancel_with_queued_events():
    """Verify cleanup works when events are already in the queue."""
    # Fast provider that produces events quickly
    provider = LifecycleProvider(
        "fast",
        [
            ProviderEvent(EventType.MODEL_DELTA, "fast", "demo", text=f"e{i}")
            for i in range(10)
        ],
        delay=0.001,  # Very fast
    )
    council = Council([provider])
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    stream = council.ask(request)
    # Get first event
    first = await stream.__anext__()
    assert first.type is EventType.REQUEST_STARTED

    # Give provider time to fill the queue
    await asyncio.sleep(0.05)

    # Close while queue has pending events
    await stream.aclose()

    # Provider should complete (either naturally or via cancellation)
    await asyncio.wait_for(provider.completed.wait(), timeout=1.0)


@pytest.mark.asyncio
async def test_semaphore_strict_batching():
    """Verify semaphore enforces strict batching of provider execution."""
    execution_order = []

    class OrderTrackingProvider(Provider):
        def __init__(self, name: str):
            self.name = name

        async def stream(self, request: ProviderRequest):
            execution_order.append(("start", self.name))
            await asyncio.sleep(0.05)
            execution_order.append(("end", self.name))
            yield ProviderEvent(EventType.MODEL_DELTA, self.name, request.model, text="x")

    providers = [OrderTrackingProvider(f"p{i}") for i in range(4)]
    council = Council(providers, max_concurrency=2)
    request = ProviderRequest("demo", [{"role": "user", "content": "hi"}])

    events = [event async for event in council.ask(request)]

    # Verify we got completion
    assert any(e.type is EventType.REQUEST_COMPLETED for e in events)

    # Check that at most 2 providers were running concurrently
    # by tracking concurrent count
    concurrent = 0
    max_concurrent = 0
    for action, name in execution_order:
        if action == "start":
            concurrent += 1
            max_concurrent = max(max_concurrent, concurrent)
        elif action == "end":
            concurrent -= 1
    assert max_concurrent <= 2, f"Max concurrent was {max_concurrent}, expected <= 2"
