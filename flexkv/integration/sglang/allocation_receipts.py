"""Consume immutable allocation receipts supplied by the serving allocator."""


def tensor_version(value):
    try:
        return value._version
    except RuntimeError:
        return None
