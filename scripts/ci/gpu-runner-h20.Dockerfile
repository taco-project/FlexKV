FROM ccr.ccs.tencentyun.com/taco/sglang:v0.5.19

# CUDA builds include the SSD transfer extension and require Ubuntu Noble's liburing.
RUN set -eu; cd /tmp; \
    packages=https://mirrors.tencent.com/ubuntu/pool/main/libu/liburing; \
    runtime=liburing2_2.5-1build1_amd64.deb; \
    headers=liburing-dev_2.5-1build1_amd64.deb; \
    curl -fsSL --retry 2 -o "$runtime" "$packages/$runtime"; \
    curl -fsSL --retry 2 -o "$headers" "$packages/$headers"; \
    printf '%s  %s\n' \
        c2aef62accee92a06263c3ad4ef46132c13e409b54296c44792a20491830a7b0 "$runtime" \
        e9d61e8b44b1e7fe5237f3203e2cf55d3c9adae6c5013b9f5c95fa09abf6b712 "$headers" | sha256sum -c -; \
    dpkg -i "$runtime" "$headers"; unlink "$runtime"; unlink "$headers"

RUN python3 -m pip install --no-cache-dir --index-url https://mirrors.tencent.com/pypi/simple \
    redis==8.2.0 expiring-dict==1.1.2

# Keep the compatibility changes previously applied to the persistent H20 container.
RUN python3 - <<'PY'
from pathlib import Path

connector = Path("/sgl-workspace/sglang/python/sglang/srt/mem_cache/storage/flexkv/flexkv_connector.py")
source = connector.read_text()
changes = {
    "is_mla = self.model_config.use_mla": "is_mla = self.model_config.kv_dim == 1",
    "is_mla=is_mla,": "kv_dim=1 if is_mla else 2,",
    "is_mla=True,": "kv_dim=1,",
    "            indexer_buffers=indexer_buffers,\n            indexer_layout=indexer_layout,\n": "",
}
for before, after in changes.items():
    if source.count(before) != 1:
        raise RuntimeError(f"Unexpected H20 SGLang connector for {before!r}")
    source = source.replace(before, after)
connector.write_text(source)
PY
