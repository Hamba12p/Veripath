"""
BasePipeline — the Aut(X) orbit representative.
Every sensor subsystem is a subclass of this; shared boilerplate lives here.
"""
import asyncio
import logging
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, AsyncGenerator, Callable, Optional

logger = logging.getLogger(__name__)


class StateBuffer:
    """Decoupling ring-buffer between sensor timing and inference timing (Phase Transition Principle)."""

    def __init__(self, maxlen: int = 30):
        self._buf: deque = deque(maxlen=maxlen)
        self._lock = asyncio.Lock()

    async def push(self, item: Any) -> None:
        async with self._lock:
            self._buf.append(item)

    async def latest(self) -> Optional[Any]:
        async with self._lock:
            return self._buf[-1] if self._buf else None

    async def window(self, n: int) -> list:
        async with self._lock:
            return list(self._buf)[-n:]

    def __len__(self) -> int:
        return len(self._buf)


class BasePipeline(ABC):
    """
    Orbit representative for all EIDS sensor pipelines.

    Subclasses implement:
        _setup()    — one-time resource acquisition
        _read()     — async generator of raw frames/samples
        _process()  — transform raw → structured result
        _teardown() — resource cleanup
    """

    def __init__(self, name: str, buffer_size: int = 30):
        self.name = name
        self.buffer = StateBuffer(maxlen=buffer_size)
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._callbacks: list[Callable] = []
        logger.info(f"[{self.name}] pipeline initialised")

    def on_result(self, cb: Callable) -> None:
        """Register a callback for each processed result."""
        self._callbacks.append(cb)

    @abstractmethod
    async def _setup(self) -> None: ...

    @abstractmethod
    async def _read(self) -> AsyncGenerator[Any, None]: ...

    @abstractmethod
    async def _process(self, raw: Any) -> Optional[dict]: ...

    async def _teardown(self) -> None:
        pass  # default: nothing to clean up

    async def _loop(self) -> None:
        await self._setup()
        try:
            async for raw in self._read():
                if not self._running:
                    break
                result = await self._process(raw)
                if result is not None:
                    await self.buffer.push(result)
                    for cb in self._callbacks:
                        try:
                            if asyncio.iscoroutinefunction(cb):
                                await cb(result)
                            else:
                                cb(result)
                        except Exception as e:
                            logger.warning(f"[{self.name}] callback error: {e}")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"[{self.name}] fatal error: {e}", exc_info=True)
        finally:
            await self._teardown()

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name=self.name)
        logger.info(f"[{self.name}] started")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info(f"[{self.name}] stopped")
