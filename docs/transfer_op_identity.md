# Transfer operation identity across processes

Graph operations keep the non-negative `TransferOp.op_id` assigned by their
creator. TransferEngine may submit an operation directly to a storage worker,
or create one replica per PP sibling for main-KV, SWA or LAYERWISE transfers.
Both paths report to the same worker completion queue.

With `spawn`, deserializing a graph does not advance the receiving process's
`TransferOp` counter. Previously, a new replica could therefore receive the same
ID as an unrelated graph operation. The child-first completion lookup would
apply a storage completion to that replica, release its buffer and decrement
its parent's pending count before the replica actually finished. Different
block counts exposed a length mismatch; equal block counts could hide it.

## Identity contract

- Graph operation IDs remain non-negative and retain their existing meaning in
  dependencies, callbacks and `CompletedOp` messages.
- TransferEngine assigns replica IDs `-2, -3, ...`, using a single counter for
  main-KV, SWA and LAYERWISE fan-out. Only its scheduler thread allocates IDs.
- `-1` remains reserved for graph completion/failure messages.
- Replica IDs are assigned before buffer registration, tracing and submission.
  They are never reused during an engine's lifetime, even after a graph drains.
- Workers still echo an integer ID. `WorkerTransferOp`,
  `WorkerLayerwiseTransferOp` and `WorkerTransferResult` preserve negative IDs;
  no completion payload or graph dependency format changes.

This separates replicas from future graph operations as well as those already
received. Merely advancing a process-local counter past currently known graph
IDs would not provide that guarantee. The existing requirement that graph IDs
and graph-operation IDs identify their caller's work remains unchanged.

## Regression coverage

`tests/test_transfer_op_id_isolation.py` runs the real selector scheduler and
worker message conversion, with a tracked CPU slot pool and controlled worker
completions. It covers:

- graphs created in a parent process and received through `spawn`;
- H2REMOTE/REMOTE2H alongside D2H replicas, equal/different block counts,
  remote-first/replica-first completion, and success/failure results;
- main-KV, SWA and LAYERWISE PP fan-out, later graphs, buffer lifetime,
  failure drain, and negative-ID transfer tracing.

These are CPU control-plane regressions. They do not execute GPU transfers,
storage I/O or a model replay. Release validation must load the rebuilt Cython
module: an installed `transfer_engine.so` takes precedence over an adjacent
replacement `transfer_engine.py`.
