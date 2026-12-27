import contextlib
import hashlib
from typing import Iterable, List, Optional, Tuple

import torch


def build_namespace(lora: Optional[object] = None,
                    salt: Optional[object] = None,
                    user: Iterable[object] = (),
                    inputs: Iterable[object] = ()) -> Optional[List[str]]:
    """Cache namespace components, each tagged with its source.

    Tags keep components from different sources apart: a cache salt equal to a
    LoRA name must not reach that adapter's blocks. ``inputs`` are digests of
    model inputs that the token ids do not carry (multimodal items, prompt
    embeddings). Returns None when there is nothing to scope by.
    """
    namespace: List[str] = []
    if lora is not None:
        namespace.append(f"lora:{lora}")
    if salt is not None:
        namespace.append(f"salt:{salt}")
    namespace.extend(f"input:{item}" for item in inputs)
    namespace.extend(f"ns:{item}" for item in user)
    return namespace or None


def vllm_input_digests(request: object) -> Tuple[str, ...]:
    """Digests of the inputs that change a vLLM request's KV but not its token ids.

    vLLM gives every multimodal item of a modality the same placeholder token
    ids and gives every prompt-embeds position token id 0, so two requests
    that differ only in an image or in their embeddings have equal token ids.
    vLLM's own block hashes add each item's identifier and position and a
    digest of the embeddings; without them FlexKV would serve one request the
    KV computed from another request's image or embeddings. The digests are
    cached on the request, whose inputs do not change.
    """
    cached: Optional[Tuple[str, ...]] = getattr(request, "_flexkv_input_digests", None)
    if cached is not None:
        return cached
    digests: List[str] = []
    mm_features = getattr(request, "mm_features", None)
    if mm_features:
        h = hashlib.sha256()
        for feature in mm_features:
            pos = feature.mm_position
            h.update(repr((feature.identifier, pos.offset, pos.length)).encode())
        digests.append("mm:" + h.hexdigest())
    prompt_embeds = getattr(request, "prompt_embeds", None)
    if prompt_embeds is not None:
        embeds = prompt_embeds.detach().contiguous().cpu()
        h = hashlib.sha256(repr((str(embeds.dtype), tuple(embeds.shape))).encode())
        h.update(embeds.view(-1).view(torch.uint8).numpy().tobytes())
        is_token_ids = getattr(request, "prompt_is_token_ids", None)
        if is_token_ids is not None:
            h.update(bytes(bool(b) for b in is_token_ids))
        digests.append("embeds:" + h.hexdigest())
    result = tuple(digests)
    with contextlib.suppress(AttributeError):
        request._flexkv_input_digests = result  # type: ignore[attr-defined]
    return result


def trtllm_input_digests(request: object) -> Tuple[str, ...]:
    """Digests of the inputs that change a TensorRT-LLM request's KV but not its token ids.

    TensorRT-LLM's input processors replace the tokens of every image or video
    with one shared placeholder id (Qwen2-VL, for example, uses
    ``vocab_size + 1``), so two requests that differ only in their media have
    equal token ids. TensorRT-LLM's own block keys add each item's content hash
    and position (``multimodal_hashes``, ``multimodal_positions``,
    ``multimodal_lengths`` on ``LlmRequest``); the digest covers the same
    fields.
    """
    hashes = getattr(request, "multimodal_hashes", None)
    if not hashes:
        return ()
    positions = getattr(request, "multimodal_positions", None) or ()
    lengths = getattr(request, "multimodal_lengths", None) or ()
    items = (tuple(tuple(int(v) for v in item) for item in hashes),
             tuple(int(p) for p in positions), tuple(int(n) for n in lengths))
    return ("mm:" + hashlib.sha256(repr(items).encode()).hexdigest(),)
