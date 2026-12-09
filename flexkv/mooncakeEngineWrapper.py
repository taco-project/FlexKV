import os
import threading
import time

from flexkv.common.debug import flexkv_logger
from flexkv.common.config import MooncakeTransferEngineConfig
from flexkv.transfer.utils import RDMATaskInfo
from flexkv.transfer.zmqHelper import NotifyMsg, NotifyStatus
from typing import Dict, List, Tuple

# Lazy import: engine module is only imported when MoonCakeTransferEngineWrapper is actually instantiated
# This allows FlexKV to work without mooncake engine installed if distributed shared memory is not needed
try:
    from mooncake import engine
    from mooncake.engine import TransferEngine
    MOONCAKE_AVAILABLE = True
except ImportError:
    MOONCAKE_AVAILABLE = False
    engine = None
    TransferEngine = None


class MoonCakeTransferEngineWrapper:
    def __init__(
        self, config: MooncakeTransferEngineConfig
    ):
        if not MOONCAKE_AVAILABLE:
            raise ImportError(
                "Mooncake engine module is not available. "
                "Please install mooncake transfer library to use distributed shared memory features. "
                "If you don't need distributed shared memory, make sure enable_kv_sharing is set to False."
            )
        
        if config is None:
            mooncake_config_path = os.environ.get("MOONCAKE_CONFIG_PATH")
            if mooncake_config_path is None:
                raise RuntimeError(
                    "MOONCAKE_CONFIG_PATH is not set. Please set the MOONCAKE_CONFIG_PATH "
                    "environment variable or pass a MooncakeTransferEngineConfig object."
                )
            self.config = MooncakeTransferEngineConfig.from_file(mooncake_config_path)
        else:
            self.config = config
        self.engine_ip = self.config.engine_ip
        self.engine_port = self.config.engine_port
        self.mooncake_addr = f"{self.engine_ip}:{self.engine_port}"
        flexkv_logger.info(f"Mooncake listen on: {self.mooncake_addr}")

        supported_backend = ["redis", "http"]
        self.metadata_backend = self.config.metadata_backend.lower()
        if self.metadata_backend not in supported_backend:
            raise ValueError(
                "Mooncake Configuration error. Currently only support "
                f" {supported_backend} metadata_backend."
            )

        # transfer engine initialize
        self.engine = TransferEngine()

        # Set Redis auth env vars for mooncake engine (it reads MC_REDIS_PASSWORD internally)
        if self.config.metadata_server_auth:
            os.environ["MC_REDIS_PASSWORD"] = self.config.metadata_server_auth
            flexkv_logger.info("Set MC_REDIS_PASSWORD environment variable for mooncake Redis authentication")

        ret = self.engine.initialize_ext(
            self.mooncake_addr,
            self.config.metadata_server,
            self.config.protocol,
            self.config.device_name,
            self.metadata_backend,
        )
        if ret != 0:
            raise RuntimeError(
                f"[MoonCakeTransferEngineWrapper] initialize_ext failed with error code: {ret}"
            )
        self._notify_lock = threading.Lock()
        self._pending_notifies: Dict[Tuple[str, int], Tuple[NotifyStatus, float]] = {}

    # mooncake operations
    def regist_buffer(self, buffer_ptr: int, buffer_size: int) -> int:
        """Register the buffer to the mooncake engine."""
        ret = self.engine.register_memory(buffer_ptr, buffer_size)
        return ret if ret == 0 else -1

    def unregist_buffer(self, buffer_ptr: int) -> int:
        """Unregister the buffer to the mooncake engine."""
        ret = self.engine.unregister_memory(buffer_ptr)
        return ret if ret == 0 else -1

    def transfer_sync_read(self, peer_engine_addr: str, src_ptr: int, dst_ptr: int, data_size: int) -> int:
        """Transfer the data synchronously."""

        ret = self.engine.transfer_sync_read(
            peer_engine_addr, dst_ptr, src_ptr, data_size
        )
        return ret if ret == 0 else -1
    
    def transfer_sync_write(self, peer_engine_addr: int, src_ptr: int, dst_ptr: int, data_size: int) -> int:
        ret = self.engine.transfer_sync_write(
            peer_engine_addr, src_ptr, dst_ptr, data_size
        )
        return ret if ret == 0 else -1
    
    def batch_transfer_sync_read(self, peer_engine_addr: str, src_ptr_list: List[int], dst_ptr_list: List[int], data_size_list: List[int])-> int:
        ret = self.engine.batch_transfer_sync_read(peer_engine_addr, dst_ptr_list, src_ptr_list, data_size_list)
        return ret if ret == 0 else -1
    
    def batch_transfer_sync_write(self, peer_engine_addr: str, src_ptr_list: List[int], dst_ptr_list: List[int], data_size_list: List[int])-> int:
        ret = self.engine.batch_transfer_sync_write(peer_engine_addr, src_ptr_list, dst_ptr_list, data_size_list)
        return ret if ret == 0 else -1
    
    def transfer_sync_write_with_notify(self, peer_engine_addr: str, src_ptr: int, dst_ptr: int, data_size: int, notify_name: str, msg : NotifyMsg) -> int:
        if not MOONCAKE_AVAILABLE:
            raise RuntimeError("Mooncake engine is not available")
        notify = engine.TransferNotify(notify_name, msg.to_string())
        ret = self.engine.transfer_sync(
            peer_engine_addr, src_ptr, dst_ptr, data_size, engine.TransferOpcode.Write, notify)
        return ret if ret == 0 else -1
    
    def transfer_failure_notify(self, peer_engine_addr: str, src_ptr: int, dst_ptr: int, notify_name: str, notify_msg: NotifyMsg):
        if not MOONCAKE_AVAILABLE:
            raise RuntimeError("Mooncake engine is not available")
        notify = engine.TransferNotify(notify_name, notify_msg.to_string())
        ret = self.engine.transfer_sync(
           peer_engine_addr, src_ptr, dst_ptr, 0, engine.TransferOpcode.Write, notify)
        return ret if ret == 0 else -1

    def wait_notify(self, peer_addr: str, task_id: int):
        """
        Wait for the notify from the remote peer. Currently, this operation will block the main thread.
        Note that because the remote ssd task is executed sequentially, here we just wait for the notify
        with a timeout. It should be pointed out that the when the tasks are executed in parallel, 
        we need to modify the implementation. Maybe we could use a map to store the tasks and their notify status,
        and design a seperate thread to poll the notifies and update the map.
        
        Input:
        peer_addr: the remote peer engine address
        task_id: the task id to wait for
        Output:
        True if the notify is received, False otherwise.
        """
        # TODO: modify the implementation to support parallel tasks.
        timeout = 5.0 # timeout after 5 seconds
        pending_ttl = 60.0
        start_time = time.monotonic()
        target_key = (peer_addr, task_id)
        while True:
            now = time.monotonic()
            with self._notify_lock:
                if self._pending_notifies:
                    expired_keys = [
                        k for k, (_, ts) in self._pending_notifies.items()
                        if now - ts > pending_ttl
                    ]
                    for k in expired_keys:
                        self._pending_notifies.pop(k, None)
                if target_key in self._pending_notifies:
                    status, _ = self._pending_notifies.pop(target_key)
                    return status == NotifyStatus.SUCCESS
                notifies = self.engine.get_notifies()
                if notifies:
                    matched_status = None
                    for notify in notifies:
                        try:
                            msg = NotifyMsg.from_string(notify.msg)
                        except Exception as exc:
                            flexkv_logger.warning(
                                f"Ignoring malformed notify from {getattr(notify, 'name', '?')}: {exc}"
                            )
                            continue
                        key = (notify.name, msg.task_id)
                        if key == target_key:
                            flexkv_logger.info(f"Received notify: {notify.name}, {notify.msg}")
                            matched_status = msg.status
                        else:
                            # Buffer unmatched notifies so concurrent tasks don't lose theirs
                            self._pending_notifies[key] = (msg.status, now)
                    if matched_status is not None:
                        return matched_status == NotifyStatus.SUCCESS

            if time.monotonic() - start_time > timeout:
                #TODO: how to cancle the transfer task
                flexkv_logger.warning(f"Timeout waiting for notify: {peer_addr}, task={task_id}")
                return False

            time.sleep(0.01) # sleep for 10 ms to avoid busy waiting
    
    # helper function
    def get_engine_addr(self):
        return self.mooncake_addr

if __name__ == "__main__":
    pass