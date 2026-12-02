from typing import Iterable, List, Optional


def build_namespace(lora: Optional[object] = None,
                    salt: Optional[object] = None,
                    user: Iterable[object] = ()) -> Optional[List[str]]:
    """Cache namespace components, each tagged with its source.

    Tags keep components from different sources apart: a cache salt equal to a
    LoRA name must not reach that adapter's blocks. Returns None when there is
    nothing to scope by.
    """
    namespace: List[str] = []
    if lora is not None:
        namespace.append(f"lora:{lora}")
    if salt is not None:
        namespace.append(f"salt:{salt}")
    namespace.extend(f"ns:{item}" for item in user)
    return namespace or None
