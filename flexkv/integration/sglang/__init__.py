"""Optional SGLang integrations, imported only when selected."""

__all__ = [
    "DecodeL3CostModel",
    "DecodeL3Reader",
    "DecodeL3Writer",
    "DirectL3Publisher",
    "PullSettings",
    "PageLayout",
    "inspect_multimodal_l3_request",
    "is_multimodal_l3_compatible",
    "try_compute_full_cache_namespace",
]


def __getattr__(name):
    from importlib import import_module

    modules = {
        "DecodeL3CostModel": "decode_l3_cost_model",
        "DecodeL3Reader": "decode_l3_reader",
        "PullSettings": "decode_l3_reader",
        "DecodeL3Writer": "decode_l3_writer",
        "DirectL3Publisher": "direct_l3_publisher",
        "PageLayout": "dsv41_decode_l3_common",
        "inspect_multimodal_l3_request": "dsv41_decode_l3_common",
        "is_multimodal_l3_compatible": "dsv41_decode_l3_common",
        "try_compute_full_cache_namespace": "dsv41_decode_l3_common",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module("." + modules[name], __name__), name)
