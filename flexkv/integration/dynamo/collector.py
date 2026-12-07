from __future__ import annotations

# TODO(nvfp4): Dynamo integration currently drives FlexKV through the vLLM
# adapter (post_init_from_vllm_config), which is the only path that applies the
# nvfp4 packed head_size fold (head_size -> head_size//2 + head_size//16). If a
# Dynamo-specific FlexKVConfig init path is ever added, mirror that fold there
# (see _warn_nvfp4_unsupported_framework in flexkv/integration/config.py);
# otherwise NVFP4 KV cache is only verified via the vLLM adapter.

from typing import TYPE_CHECKING, Iterable, List, Optional, Tuple
from queue import Queue
import threading
import numpy as np

if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent

class KVEventCollector:
    def __init__(self) -> None:
        self.events: List['KVCacheEvent'] = []
        self._event_lock = threading.Lock()
        self._work_queue: Queue[Optional[Tuple[
            str,
            np.ndarray,
            int,
            Optional[int],
            Optional[str]
        ]]] = Queue()
        self._worker = threading.Thread(target=self._run_worker,
                                        name='kv-event-collector',
                                        daemon=True)
        self._worker.start()

    def _run_worker(self) -> None:
        while True:
            item = self._work_queue.get()
            if item is None: # Deliberately enqueued to signal shutdown
                self._work_queue.task_done()
                break
            event_type, block_hashes, block_size, lora_id, medium = item
            event: 'KVCacheEvent' = self._create_event(
                event_type=event_type,
                block_hashes=block_hashes,
                block_size=block_size,
                lora_id=lora_id,
                medium=medium,
            )
            with self._event_lock:
                self.events.append(event)
            self._work_queue.task_done()

    def close(self) -> None:
        self._work_queue.put(None)
        self._worker.join()

    @staticmethod
    def _encode_event_hashes(block_hashes: np.ndarray) -> list[int]:
        if isinstance(block_hashes, np.ndarray) and block_hashes.ndim == 2 and block_hashes.shape[1] == 2:
            # MessagePack (used by vLLM KVEventPublisher) supports up to 64-bit integers.
            # Emit the low 64 bits as an unsigned uint64 int to match prior event schema.
            return [int(lo) & 0xFFFFFFFFFFFFFFFF for lo, _ in block_hashes.tolist()]
        return [int(h) & 0xFFFFFFFFFFFFFFFF for h in block_hashes.tolist()]

    def _create_event(
        self,
        event_type: str,
        block_hashes: np.ndarray,
        block_size: int,
        lora_id: Optional[int] = None,
        medium: Optional[str] = None,
    ) -> 'KVCacheEvent':
        from vllm.distributed.kv_events import BlockRemoved, BlockStored

        encoded_hashes = self._encode_event_hashes(block_hashes)
        if event_type == 'BlockStored':
            return BlockStored(
                block_hashes=encoded_hashes,
                parent_block_hash=None,
                token_ids=[],
                block_size=block_size,
                lora_id=lora_id,
                medium=medium,
                lora_name=None,
            )
        elif event_type == 'BlockRemoved':
            return BlockRemoved(
                block_hashes=encoded_hashes,
                medium=medium,
            )

        raise ValueError(f'Unknown event type: {event_type}')

    def publish_stored(
        self,
        block_hashes: np.ndarray,
        block_size: int = 16,
        lora_id: Optional[int] = None,
        medium: Optional[str] = 'CPU',
    ) -> None:
        self._work_queue.put((
            'BlockStored',
            block_hashes,
            block_size,
            lora_id,
            medium,
        ))

    def publish_removed(
        self,
        block_hashes: np.ndarray,
        medium: Optional[str] = 'CPU',
    ) -> None:
        self._work_queue.put((
            'BlockRemoved',
            block_hashes,
            0,    # Unused
            None, # Unused
            medium,
        ))

    def take_events(self) -> Iterable['KVCacheEvent']:
        with self._event_lock:
            events = self.events
            self.events = []
        return events
