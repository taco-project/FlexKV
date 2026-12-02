"""Prepare PP1 layerwise destinations without per-request CPU readbacks.

All ranks snapshot and validate their own mappings before the leader submits
one merged operation. A failed preflight retains the held GETs and destination
records; a failed launch acknowledgement additionally prevents cancellation.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, List

import torch

from flexkv.integration.sglang.comm import FlexKVScatterChannel

if TYPE_CHECKING:
    from flexkv.integration.sglang.connector import FlexKVConnector


def _snapshot_mapping_group(connector: FlexKVConnector, members: list) -> None:
    if not members:
        return
    full = [member.slot_mapping for member in members]
    raw_swa = [member.swa_slot_mapping for member in members]
    for tensors in (full, [value for value in raw_swa if value is not None]):
        if tensors and any(
            value.ndim != 1 or value.device != tensors[0].device for value in tensors
        ):
            raise RuntimeError("Batch mappings must be vectors on one device")
    sizes = [int(value.numel()) for value in full]
    cpu_full = connector._to_cpu_int64(torch.cat(full))
    swa = [value for value in raw_swa if value is not None]
    cpu_swa = connector._to_cpu_int64(torch.cat(swa)) if swa else None
    full_views = cpu_full.split(sizes)
    swa_views = []
    offset = 0
    for value in raw_swa:
        size = 0 if value is None else int(value.numel())
        tail = (
            None
            if value is None
            else connector._mapped_swa_tail(cpu_swa[offset : offset + size])
        )
        swa_views.append(tail)
        offset += size
    # Publish only after every snapshot and tail validation succeeds. Views
    # retain the owning CPU snapshots through graph submission.
    for member, full_view, swa_view in zip(members, full_views, swa_views, strict=True):
        member.slot_mapping = full_view
        member.swa_slot_mapping = swa_view


def snapshot_mappings(connector: FlexKVConnector, members: list) -> None:
    from .allocation_receipts import tensor_version

    cpu, gpu = [], []
    for member in members:
        source = getattr(member, "_l2_gpu_receipt_source", None)
        if source is not None and tensor_version(source[0]) != source[1]:
            member.slot_mapping = source[0]
            translate = getattr(
                getattr(connector, "_kvcache", None),
                "translate_loc_from_full_to_swa",
                None,
            )
            member.swa_slot_mapping = (
                translate(source[0])
                if connector._swa_kv_pool is not None and translate
                else None
            )
        if (
            source is not None
            and member.slot_mapping.device.type == "cpu"
            and (
                member.swa_slot_mapping is None
                or member.swa_slot_mapping.device.type == "cpu"
            )
        ):
            full, swa = member.slot_mapping, member.swa_slot_mapping
            if (
                full.dtype != torch.int64
                or full.ndim != 1
                or full.numel() != source[0].numel()
            ):
                raise RuntimeError("Invalid owned CPU slot snapshot")
            if swa is not None and (swa.dtype != torch.int64 or swa.ndim != 1):
                raise RuntimeError("Invalid owned CPU SWA snapshot")
            member.swa_slot_mapping = (
                None if swa is None else connector._mapped_swa_tail(swa)
            )
            connector._l2_cpu_slot_nocopy = (
                getattr(connector, "_l2_cpu_slot_nocopy", 0) + 1
            )
            continue
        (cpu if member.slot_mapping.device.type == "cpu" else gpu).append(member)
    _snapshot_mapping_group(connector, cpu)
    _snapshot_mapping_group(connector, gpu)


def _destination_digest(connector: FlexKVConnector, members: list) -> bytes:
    """Fingerprint the ordered CPU block IDs that the leader supplies for every rank."""
    config = getattr(connector, "cache_config", None)
    # Without cache geometry, comparing every slot is conservative.
    full_stride = getattr(config, "tokens_per_block", 1)
    swa_stride = getattr(getattr(config, "swa", None), "tokens_per_block", None) or full_stride
    digest = hashlib.sha256()
    for member in members:
        for slots, stride in (
            (member.slot_mapping, full_stride),
            (member.swa_slot_mapping, swa_stride),
        ):
            if slots is None:
                digest.update(b"\x00")
                continue
            # KVTaskEngine._set_slot_mapping_impl consumes one ID per physical block.
            block_ids = slots.numpy()[::stride] // stride
            digest.update(b"\x01")
            digest.update(len(block_ids).to_bytes(8, "little"))
            digest.update(block_ids)
    return digest.digest()


def flush_batched_mappings(connector: FlexKVConnector, request_ids: List[str]) -> None:
    if connector._layerwise_batch_launch_error:
        raise RuntimeError("Previous layerwise batch has unknown launch status")
    prepared = connector._prepared_layerwise_loads
    members = [prepared[rid] for rid in request_ids if rid in prepared]
    sync = connector._sync_ctx
    counter = connector.layer_done_counter
    generation = getattr(connector, "_layerwise_generation", 0)
    local_error = None
    destinations = None
    try:
        if len(set(request_ids)) != len(request_ids):
            raise RuntimeError("Duplicate request in admitted layerwise batch")
        if set(prepared) - set(request_ids):
            raise RuntimeError("Prepared restore was not admitted to this batch")
        if any(member.producer_id != -1 for member in prepared.values()):
            raise RuntimeError("Cannot mix registered and deferred mappings")
        snapshot_mappings(connector, members)
        if members and sync.needs_sync:
            destinations = _destination_digest(connector, members)
    except Exception as exc:
        local_error = str(exc)
    try:
        entries = [
            (
                rid,
                prepared[rid].task_id,
                int(prepared[rid].slot_mapping.numel()),
                0 if prepared[rid].swa_slot_mapping is None else int(prepared[rid].swa_slot_mapping.numel()),
            )
            for rid in request_ids
            if rid in prepared
        ]
    except Exception as exc:
        local_error = local_error or str(exc)
        entries = []
    producer_id = -1
    selected = False
    selection_error = local_error
    if sync.is_sync_leader and entries and selection_error is None:
        try:
            if counter.consumer_index != -1:
                raise RuntimeError("A previous layerwise consumer is still active")
            producer_id = counter.update_producer()
            selected = True
            if counter.expected_transfer_count(producer_id, allow_unclaimed_active=True) != 1:
                raise RuntimeError("Fresh counter has an unexpected signal count")
        except Exception as exc:
            selection_error = str(exc)
    manifest = dict(
        entries=entries,
        destinations=destinations,
        generation=generation,
        producer_id=producer_id,
        error=selection_error,
    )
    # Empty local preparations still participate: another rank may have a
    # different member set, which must be rejected before any DMA starts.
    if sync.needs_sync:
        manifest = sync.scatter(manifest, channel=FlexKVScatterChannel.LAYERWISE_BATCH)
    registered = []
    task_ids = [member.task_id for member in members]
    try:
        if local_error or manifest["error"]:
            raise RuntimeError(local_error or manifest["error"])
        if manifest["entries"] != entries or manifest["generation"] != generation:
            raise RuntimeError("Layerwise batch members or generation differ across ranks")
        if manifest["destinations"] != destinations:
            raise RuntimeError("Layerwise restore destination blocks differ across ranks")
        if any(tid < 0 for tid in task_ids) or len(set(task_ids)) != len(task_ids):
            raise RuntimeError("Invalid or duplicate held layerwise GET task")
        if any(entry[2] <= 0 for entry in entries):
            raise RuntimeError("Layerwise restore destinations must be nonempty")
        producer_id = int(manifest["producer_id"])
        if members:
            if counter.consumer_index != -1:
                raise RuntimeError("A previous layerwise consumer is still active")
            if counter.expected_transfer_count(producer_id, allow_unclaimed_active=sync.is_sync_leader) != 1:
                raise RuntimeError("Layerwise counter is not reusable on this rank")
        elif producer_id != -1:
            raise RuntimeError("Empty layerwise batch selected a producer")
        for index, task_id in enumerate(task_ids):
            registered.append((task_id, False))
            if sync.is_sync_leader:
                counter.register_task(task_id, producer_id)
            else:
                counter.register_task_with_explicit_counter_id(task_id, producer_id)
            counter.set_consumer(task_id)
            # Release Cython builds use wraparound=False: a negative index
            # would write to ob_item[-1] and DECREF a dangling PyObject*.
            registered[index] = (task_id, True)
            if counter.events[producer_id].pending_transfers() != index + 1:
                raise RuntimeError("Layerwise counter changed during registration")
        if members:
            counter.validate_prepared_batch(task_ids, producer_id)
    except Exception as exc:
        local_error = str(exc)
    connector._layerwise_generation = generation + max(1, len(entries))
    ready = int(local_error is None)
    if sync.needs_sync:
        ready = sync.all_reduce_min(ready)
    if not ready:
        cleanup_error = None
        try:
            for task_id, added in reversed(registered):
                added = added or task_id in counter._consumer_task_ids
                counter.rollback_prepared_transfer(task_id, producer_id, transfer_added=added)
            if sync.is_sync_leader and selected and not registered:
                counter.abort_unregistered_selection(producer_id)
            if selected or registered:
                event = counter.events[producer_id]
                if (
                    counter.consumer_index == producer_id
                    or event.pending_transfers() != 0
                    or not event._finished
                    or counter._consumer_task_ids
                    or any(tid in counter._task_to_producer for tid in task_ids)
                ):
                    raise RuntimeError("Layerwise rollback left unresolved receipts")
        except Exception as exc:
            cleanup_error = str(exc)
        clean = int(cleanup_error is None)
        if sync.needs_sync:
            clean = sync.all_reduce_min(clean)
        if not clean:
            connector._layerwise_batch_launch_error = "Layerwise counter rollback failed"
        raise RuntimeError(local_error or cleanup_error or "Another rank rejected the layerwise batch")
    if not members:
        return
    for member in members:
        member.producer_id = producer_id
    connector._launch_prepared_layerwise_batch(members, task_ids, producer_id)
