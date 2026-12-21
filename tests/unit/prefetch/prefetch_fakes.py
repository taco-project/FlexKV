"""Deterministic backend/clock for PrefetchCoordinator tests."""
import itertools
from types import SimpleNamespace as NS


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Backend:
    """One reserved byte per block; each chunk is one graph."""
    begin = staticmethod(lambda *args, **kwargs: object())
    cancel_query = staticmethod(lambda context: None)
    result_end = staticmethod(lambda context, committed: committed)

    def __init__(self, start=0, target=20):
        self.start, self.target = start, target
        self.sent, self.commits, self.releases, self.allocations = [], [], [], set()
        self.submit_batch, self.graph_ids = self.sent.extend, itertools.count()

    def resolve(self, context):
        return self.start, self.target

    def reserve(self, context, begin, target, options, available_bytes):
        if available_bytes < 1:
            return None
        end = min(target, begin + options.chunk_max_blocks, begin + available_bytes)
        chunk = NS(begin=begin, end=end, nbytes=end - begin, done=False,
                   graph=NS(graph_id=next(self.graph_ids)), success=end - begin)
        self.allocations.add(chunk.graph.graph_id)
        return chunk

    def complete(self, chunk, completion):
        chunk.done = completion.op_id == -1
        chunk.success = getattr(completion, "success", chunk.success)

    def commit(self, context, chunk):
        self.allocations.remove(chunk.graph.graph_id)
        self.commits.append(chunk)
        return chunk.begin + chunk.success

    def discard(self, context, chunk):
        self.allocations.remove(chunk.graph.graph_id)

    def release(self, context):
        assert context not in self.releases
        self.releases.append(context)


def finish(coordinator, chunk, success=None):
    completion = NS(graph_id=chunk.graph.graph_id, op_id=-1)
    if success is not None:
        completion.success = success
    return coordinator.on_completion(completion)
