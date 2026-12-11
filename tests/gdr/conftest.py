"""The native CPU contract compiles C++; keep it explicitly opted in."""
import os

collect_ignore = [] if os.environ.get("FLEXKV_RUN_GDR_TESTS") == "1" else ["test_contracts.py"]
