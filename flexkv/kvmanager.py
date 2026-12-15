# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional, Tuple, List, Dict, Union, Iterable, Sequence
import time

import numpy as np
import torch

from flexkv import c_ext
from flexkv.server.client import KVDPClient
from flexkv.server.server import KVServer, DPClient
from flexkv.kvtask import KVTaskEngine, KVResponse
from flexkv.common.amdgpu_version import log_amdgpu_driver_version_once
from flexkv.prefetch.types import PrefetchCapabilities, PrefetchHandle, PrefetchOptions, PrefetchSnapshot
from flexkv.common.config import (
    CacheConfig,
    GLOBAL_CONFIG_FROM_ENV,
    ModelConfig,
    MooncakeTransferEngineConfig,
    uses_server_client_mode,
)
from flexkv.integration.dynamo.collector import KVEventCollector
from flexkv.common.debug import eviction_log_aggregator, flexkv_logger
from flexkv.common.type import MatchResultAccel, PutTokenRange, StoreMatch
from flexkv.cache.redis_meta import RedisMeta


class KVManager:
    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 dp_client_id: int = 0,
                 server_recv_port: str = "",
                 gpu_register_port: str = "",
                 event_collector: Optional[KVEventCollector] = None):
        log_amdgpu_driver_version_once()
        # Use the curated ``__str__`` summaries. Dataclass repr includes
        # credential-bearing fields such as ``redis_password``.
        flexkv_logger.info(
            "[FlexKV-CONFIG] operation=config act=load status=success "
            "component=kv_manager commit=%s model_config=%s cache_config=%s",
            getattr(c_ext, "__git_commit__", "unknown"),
            model_config,
            cache_config,
        )
        self.model_config = model_config
        self.cache_config = cache_config
        self.dp_client_id = dp_client_id

        if server_recv_port != "":
            self.server_recv_port = server_recv_port
        else:
            self.server_recv_port = GLOBAL_CONFIG_FROM_ENV.server_recv_port
        if gpu_register_port != "":
            self.gpu_register_port = gpu_register_port
        else:
            self.gpu_register_port = self.server_recv_port + "_gpu_register"

        flexkv_logger.info(
            f"[KVManager] IPC ports: server_recv_port={self.server_recv_port}, "
            f"gpu_register_port={self.gpu_register_port}"
        )

        self.server_client_mode = uses_server_client_mode(model_config)
        self._store_rpc_executor = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="flexkv-store-rpc")
                                    if self.server_client_mode else None)
        self.server_launch_mode = GLOBAL_CONFIG_FROM_ENV.server_launch_mode
        if self.server_launch_mode not in ("embedded", "external"):
            raise ValueError(
                "FLEXKV_SERVER_LAUNCH_MODE must be embedded or external, "
                f"got {self.server_launch_mode!r}"
            )
        if self.server_launch_mode == "external" and not self.server_client_mode:
            raise ValueError(
                "FLEXKV_SERVER_LAUNCH_MODE=external requires server-client mode"
            )

        flexkv_logger.info(
            f"[KVManager] instance_num={model_config.instance_num}, dp_size={model_config.dp_size}, "
            f"server_client_mode={self.server_client_mode}, "
            f"server_launch_mode={self.server_launch_mode}"
        )

        self.redis_meta_client = None
        self.enable_mps = GLOBAL_CONFIG_FROM_ENV.enable_mps
        self.owns_mps = self.enable_mps and self.server_launch_mode != "external"

        if self.server_client_mode:
            if self.server_launch_mode == "embedded" and dp_client_id == 0:
                self.server_handle = KVServer.create_server(model_config=model_config,
                                                            cache_config=cache_config,
                                                            gpu_register_port=self.gpu_register_port,
                                                            server_recv_port=self.server_recv_port,
                                                            inherit_env=False)

            else:
                self.server_handle = None
            self.dp_client = KVDPClient(
                self.server_recv_port,
                model_config=model_config,
                dp_client_id=dp_client_id,
                swa_enabled=bool(cache_config.swa is not None and cache_config.swa.enabled),
                mamba_enabled=bool(getattr(cache_config, "mamba", None)
                                   and cache_config.mamba.enabled),
            )
        else:
            # In non-server_client_mode, create RedisMeta here and pass to KVTaskEngine
            if self.cache_config.enable_kv_sharing:
                flexkv_logger.info(f"[kv manager] initializing RedisMeta and connection to "
                                   f"{self.cache_config.redis_host}:{self.cache_config.redis_port}")
                self.redis_meta_client = RedisMeta(
                    self.cache_config.redis_host,
                    self.cache_config.redis_port,
                    self.cache_config.redis_password,
                    self.cache_config.local_ip,
                    node_ttl_seconds=self.cache_config.node_ttl_seconds,
                )
                self.redis_meta_client.init_meta()
                # update distributed_node_id
                self.cache_config.distributed_node_id = self.redis_meta_client.get_node_id()

            self.server_handle = None
            self.kv_task_engine = KVTaskEngine(
                model_config,
                self.cache_config,
                self.gpu_register_port,
                redis_meta=self.redis_meta_client,
                event_collector=event_collector,
            )

    def start(self) -> None:
        if self.owns_mps:
            if getattr(torch.version, "hip", None):
                flexkv_logger.debug("MPS skipped: ROCm does not support CUDA MPS")
            else:
                subprocess.run(['nvidia-cuda-mps-control', '-d'], check=False)
                flexkv_logger.debug("MPS started")

        if not self.server_client_mode:
            self.kv_task_engine.start()
        else:
            # send the start request to the server
            self.dp_client.start_server_and_register()

    def is_ready(self) -> bool:
        if self.server_client_mode:
            return self.dp_client.is_ready()
        else:
            return self.kv_task_engine.is_ready()

    def shutdown(self) -> None:
        flexkv_logger.info("[FLEXKV] KVManager.shutdown begin.")
        if self.server_client_mode:
            executor = getattr(self, "_store_rpc_executor", None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            try:
                eviction_log_aggregator.flush()
                if self.server_launch_mode == "external":
                    self.dp_client.unregister()
                else:
                    self.dp_client.shutdown()
            finally:
                self.dp_client.close()
                if executor is not None:
                    executor.shutdown(wait=True)
                if self.server_handle is not None:
                    self.server_handle.shutdown()
                    self.server_handle = None
        else:
            eviction_log_aggregator.flush()
            self.kv_task_engine.shutdown()

        if self.owns_mps and not getattr(torch.version, "hip", None):
            flexkv_logger.info(
                "MPS is enabled. To stop MPS daemon manually, run: "
                "'echo quit | nvidia-cuda-mps-control'"
            )
        flexkv_logger.info("[FLEXKV] KVManager.shutdown done.")

    def get_async(self,
                  token_ids: Union[torch.Tensor, np.ndarray],
                  slot_mapping: Union[torch.Tensor, np.ndarray],
                  token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                  namespace: Optional[List[str]] = None,
                  ) -> int:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(slot_mapping, torch.Tensor):
            slot_mapping = slot_mapping.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        if self.server_client_mode:
            task_id = self.dp_client.get_async(token_ids,
                                               slot_mapping,
                                               token_mask,
                                               namespace=namespace)
        else:
            task_id, _ = self.kv_task_engine.get_async(
                token_ids=token_ids,
                slot_mapping=slot_mapping,
                token_mask=token_mask,
                namespace=namespace,
            )
        return task_id

    def get_match(self,
                  token_ids: Union[torch.Tensor, np.ndarray],
                  token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                  cpu_only: bool = False,
                  namespace: Optional[List[str]] = None,
                  swa_aware: bool = False,
                  prepared_prefix=None,
                  *,
                  count_only: bool = False,
                  mamba_aware: bool = False,
                  mamba_draft_only: bool = False,
                  ) -> Tuple[int, Union[np.ndarray, int]]:
        """Match a prefix and build the load graph; return (task_id, mask).

        ``swa_aware=True`` clamps the Full-KV transfer to the reusable SWA window
        (from the same single match); the SWA window is the trailing block of the
        returned mask, which the caller reads directly. ``swa_aware=False``
        (default) is the plain path.
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        if self.server_client_mode:
            task_id, mask = self.dp_client.get_match(
                token_ids, token_mask, cpu_only=cpu_only, namespace=namespace,
                swa_aware=swa_aware,
                **({"mamba_aware": True} if mamba_aware else {}),
                **({"count_only": True} if count_only else {}),
                **({"prepared_prefix": prepared_prefix} if prepared_prefix is not None else {}),
                **({"mamba_draft_only": True} if mamba_draft_only else {}),
            )
        else:
            prepared_seq = None
            runtime = getattr(self.kv_task_engine, '_runtime', None)
            can_inline = getattr(runtime, 'can_run_inline', None)
            if (
                prepared_prefix is not None
                and runtime is not None
                and can_inline is not None
                and not runtime.is_owner
                and not can_inline()
            ):
                prepared_seq = prepared_prefix.match(
                    token_ids, self.kv_task_engine.cache_config.tokens_per_block, namespace
                )
                if prepared_seq is not None:
                    prepared_prefix = None
            extra = {}
            if mamba_draft_only:
                extra["mamba_draft_only"] = True
            if prepared_prefix is not None:
                extra['prepared_prefix'] = prepared_prefix
            if count_only:
                extra['count_only'] = True
            if prepared_seq is not None:
                extra['prepared_sequence'] = prepared_seq
            task_id, mask = self.kv_task_engine.get_match(
                token_ids=token_ids,
                token_mask=token_mask,
                cpu_only=cpu_only,
                namespace=namespace,
                swa_aware=swa_aware,
                **({"mamba_aware": True} if mamba_aware else {}),
                **extra,
            )
        return task_id, mask

    def put_async(self,
                  token_ids: Union[torch.Tensor, np.ndarray],
                  slot_mapping: Union[torch.Tensor, np.ndarray],
                  token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                  namespace: Optional[List[str]] = None,
                  ) -> int:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(slot_mapping, torch.Tensor):
            slot_mapping = slot_mapping.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        if self.server_client_mode:
            task_id = self.dp_client.put_async(token_ids, slot_mapping, token_mask,
                                               namespace=namespace)
        else:
            task_id, _ = self.kv_task_engine.put_async(
                token_ids=token_ids,
                slot_mapping=slot_mapping,
                token_mask=token_mask,
                namespace=namespace,
            )
        return task_id

    def put_match(self,
                  token_ids: Union[torch.Tensor, np.ndarray],
                  token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
                  namespace: Optional[List[str]] = None,
                  *,
                  compact_result: bool = False,
                  mamba_aware: bool = False,
                  skip_empty: bool = False,
                  prepared_remote_match: Optional[StoreMatch] = None,
                  ) -> Optional[Tuple[int, Union[np.ndarray, PutTokenRange]]]:
        """Reserve a PUT. With skip_empty, retire empty graphs and return ID -1."""
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.numpy()
        if self.server_client_mode:
            if compact_result:
                raise ValueError("Compact PUT results require an in-process manager")
            if prepared_remote_match is not None:
                raise ValueError("Prepared store lookup requires an in-process manager")
            return self.dp_client.put_match(token_ids, token_mask,
                                            namespace=namespace, skip_empty=skip_empty,
                                            **({"mamba_aware": True} if mamba_aware else {}))
        return self.kv_task_engine.put_match(
            token_ids=token_ids,
            token_mask=token_mask,
            namespace=namespace,
            compact_result=compact_result,
            skip_empty=skip_empty,
            prepared_remote_match=prepared_remote_match,
            **({"mamba_aware": True} if mamba_aware else {}),
        )

    def _submit_store_operation(self, fn, *args, **kwargs):
        if self.server_client_mode:
            return self._store_rpc_executor.submit(fn, *args, **kwargs)
        runtime = getattr(self.kv_task_engine, "_runtime", None)
        if runtime is not None:
            return runtime.submit(fn, *args, **kwargs)
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def put_match_batch(self, requests, *, validate_slots=None):
        if validate_slots is not None:
            validate_slots()
        records = [dict(request, token_ids=np.asarray(request["token_ids"])) for request in requests]
        if self.server_client_mode:
            return self.dp_client.put_match_batch(records)
        return self.kv_task_engine.put_match_batch(records, dp_client_id=self.dp_client_id)

    def put_match_batch_async(self, requests, *, validate_slots=None):
        return self._submit_store_operation(self.put_match_batch, requests, validate_slots=validate_slots)

    def launch_async(self, task_ids, slot_mappings, **kwargs):
        return self._submit_store_operation(
            self.launch, task_ids, slot_mappings, wait_for_dispatch=True, **kwargs)

    def cancel_async(self, task_ids):
        if self.server_client_mode:
            return self._submit_store_operation(self.dp_client.cancel_tasks, task_ids, wait_for_reply=True)
        return self._submit_store_operation(self.cancel, task_ids)

    def prefetch_async(self,
                       token_ids: np.ndarray,
                       namespace: Optional[List[str]] = None,
                       swa_aware: bool = False,
                       mamba_aware: bool = False) -> int:
        """Launch prefetch; return the task_id.

        The prefetch is fire-and-forget at launch time. Callers poll progress
        via ``try_wait``/``wait`` — the returned ``KVResponse.return_mask`` is
        rewritten to the CPU-tree state at graph completion (post-commit), so
        ``sum(return_mask)`` is the authoritative usable-token count.

        ``swa_aware=True`` plans a joint Full+SWA REMOTE2H so the SWA snapshot
        lands on the local CPU SWA pool alongside the Full-KV prefix. The tree
        keeps the invariant "SWA present ⇒ Full ready up to this node" —
        partial Full or SWA failure frees the SWA slot; only the Full prefix
        (if any) stays on the tree.
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if self.server_client_mode:
            task_id = self.dp_client.prefetch_async(
                token_ids, namespace=namespace, swa_aware=swa_aware,
                **({"mamba_aware": True} if mamba_aware else {}))
        else:
            task_id = self.kv_task_engine.prefetch_async(
                token_ids,
                namespace=namespace,
                swa_aware=swa_aware,
                mamba_aware=mamba_aware,
            )
        return task_id

    def prefetch_capabilities(self) -> PrefetchCapabilities:
        if self.server_client_mode:
            return self.dp_client.prefetch_control("capabilities")
        return self.kv_task_engine.prefetch_capabilities()

    def start_prefetch(
        self, token_ids: Union[np.ndarray, torch.Tensor], options: Optional[PrefetchOptions] = None,
        namespace: Optional[List[str]] = None,
    ) -> PrefetchHandle:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.numpy()
        if self.server_client_mode:
            return self.dp_client.prefetch_control(
                "start", token_ids=token_ids, options=options, namespace=namespace)
        return self.kv_task_engine.start_prefetch(token_ids, options, namespace)

    def progress_prefetch(
        self, handles: Sequence[PrefetchHandle], demand_handles: Sequence[PrefetchHandle] = (),
    ) -> Dict[PrefetchHandle, PrefetchSnapshot]:
        if self.server_client_mode:
            return self.dp_client.prefetch_control("progress", handles=handles, demand_handles=demand_handles)
        return self.kv_task_engine.progress_prefetch(handles, demand_handles)

    def poll_prefetch(
        self, handles: Sequence[PrefetchHandle]
    ) -> Dict[PrefetchHandle, PrefetchSnapshot]:
        return self.progress_prefetch(handles)

    def enable_queued_prefetch(self):
        if self.server_client_mode:
            raise RuntimeError("queued prefetch requires the in-process FlexKV runtime")
        return self.kv_task_engine.enable_queued_prefetch()

    def notify_prefetch_demand(
        self, handles: Sequence[PrefetchHandle]
    ) -> Dict[PrefetchHandle, PrefetchSnapshot]:
        return self.progress_prefetch(handles, demand_handles=handles)

    def stop_prefetch(self, handle: PrefetchHandle, reason: str = "request_abort") -> PrefetchSnapshot:
        if self.server_client_mode:
            return self.dp_client.prefetch_control("stop", handle=handle, reason=reason)
        return self.kv_task_engine.stop_prefetch(handle, reason)

    def release_prefetch(self, handle: PrefetchHandle) -> None:
        if self.server_client_mode:
            return self.dp_client.prefetch_control("release", handle=handle)
        return self.kv_task_engine.release_prefetch(handle)

    def wait_prefetch(self, handle: PrefetchHandle, timeout_s: float = 20.0) -> PrefetchSnapshot:
        deadline = time.monotonic() + max(0, timeout_s)
        while True:
            snapshot = self.poll_prefetch([handle])[handle]
            if snapshot.terminal:
                return snapshot
            if time.monotonic() >= deadline:
                raise TimeoutError("prefetch wait timed out; session remains active")
            time.sleep(min(0.002, max(0, deadline - time.monotonic())))

    def launch(self,
               task_ids: Union[int, List[int]],
               slot_mappings: Union[np.ndarray, List[np.ndarray], torch.Tensor, List[torch.Tensor]],
               swa_slot_mappings: Optional[
                   Union[np.ndarray, List[Optional[np.ndarray]], torch.Tensor, List[Optional[torch.Tensor]]]
               ] = None,
               as_batch: bool = False,
               layerwise_transfer: bool = False,
               counter_id: int = 0,
               *,
               mamba_slot_mappings=None,
               wait_for_dispatch: bool = False) -> List[int]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        if not isinstance(slot_mappings, List):
            slot_mappings = [slot_mappings]
        if isinstance(slot_mappings[0], torch.Tensor):
            slot_mappings = [slot_mapping.numpy() for slot_mapping in slot_mappings]
        # SWA GPU slot_mappings (optional): the connector supplies these only when
        # it registered an SWA GPU pool and the request has an SWA reuse window.
        if swa_slot_mappings is not None and not isinstance(swa_slot_mappings, List):
            swa_slot_mappings = [swa_slot_mappings]
        if isinstance(swa_slot_mappings, List):
            swa_slot_mappings = [
                sm.numpy() if isinstance(sm, torch.Tensor) else sm
                for sm in swa_slot_mappings
            ]
        if mamba_slot_mappings is not None:
            if not isinstance(mamba_slot_mappings, list):
                mamba_slot_mappings = [mamba_slot_mappings]
            mamba_slot_mappings = [
                sm.numpy() if isinstance(sm, torch.Tensor) else sm
                for sm in mamba_slot_mappings
            ]
        if self.server_client_mode:
            return self.dp_client.launch_tasks(
                task_ids=task_ids,
                slot_mappings=slot_mappings,
                swa_slot_mappings=swa_slot_mappings,
                **({"mamba_slot_mappings": mamba_slot_mappings}
                   if mamba_slot_mappings is not None else {}),
                as_batch=as_batch,
                layerwise_transfer=layerwise_transfer,
                counter_id=counter_id,
                wait_for_dispatch=wait_for_dispatch,
            )
        else:
            return self.kv_task_engine.launch_tasks(
                task_ids,
                slot_mappings,
                swa_slot_mappings=swa_slot_mappings,
                **({"mamba_slot_mappings": mamba_slot_mappings}
                   if mamba_slot_mappings is not None else {}),
                as_batch=as_batch,
                layerwise_transfer=layerwise_transfer,
                counter_id=counter_id,
            )

    def cancel(self, task_ids: Union[int, List[int]], *, best_effort: bool = False) -> None:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        if self.server_client_mode:
            if best_effort:
                self.dp_client.cancel_tasks(task_ids, best_effort=True)
            else:
                self.dp_client.cancel_tasks(task_ids)
        else:
            self.kv_task_engine.cancel_tasks(task_ids)

    def wait(self,
             task_ids: Union[int, List[int]],
             timeout: float = 20.0,
             completely: bool = False) -> Dict[int, KVResponse]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        if self.server_client_mode:
            return self.dp_client.wait(task_ids, timeout, completely)
        else:
            return self.kv_task_engine.wait(task_ids, timeout, completely)

    def try_wait(self, task_ids: Union[int, List[int]]) -> Dict[int, KVResponse]:
        if isinstance(task_ids, int):
            task_ids = [task_ids]
        if self.server_client_mode:
            return self.dp_client.try_wait(task_ids)
        else:
            return self.kv_task_engine.try_wait(task_ids)

    # Only for testing
    def _clear_cpu_cache(self) -> None:
        if self.server_client_mode:
            flexkv_logger.error("clear_cache is not supported in server client mode")
            return
        else:
            self.kv_task_engine._clear_cpu_cache()

    def reset(self) -> None:
        """Invalidate the cache across all tiers (CPU + SSD + remote): drop the
        radix tree and free the mempool.

        Call after a weight update so KV computed against stale weights is not
        reused. Works in both in-process and server-client mode. Cheap and
        idempotent (resetting an already-empty tree/mempool is a no-op).
        """
        if self.server_client_mode:
            self.dp_client.reset()
        else:
            self.kv_task_engine.reset_cache()

    @property
    def supports_queued_cpu_prefix_probe(self):
        return not self.server_client_mode and self.kv_task_engine.supports_queued_cpu_prefix_probe

    def submit_cpu_prefix_probe(self, prefixes, *, swa_aware):
        if not self.supports_queued_cpu_prefix_probe:
            return None
        return self.kv_task_engine.submit_cpu_prefix_probe(prefixes, swa_aware=swa_aware)

    def peek_cpu_prefix_batch(self, specs):
        """Observation-only local prefix lengths; no restore ownership."""
        if self.server_client_mode:
            return self.dp_client.peek_cpu_prefix_batch(specs)
        return self.kv_task_engine.peek_cpu_prefix_batch(specs)
