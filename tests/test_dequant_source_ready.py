"""Non-consuming copy readiness must not retire layer fences or ownership."""
import os
import pytest
from flexkv.integration.sglang.comm import FlexKVLayerDoneCounter

@pytest.fixture
def counter():
 c=FlexKVLayerDoneCounter(3)
 yield c
 for e in c.events:e.close()

def arm(c,task=17):
 p=c.update_producer();c.register_task(task,p);c.set_consumer(task)
 return c.events[p]

def notify(e,layers=None,count=1):
 for i in range(3) if layers is None else layers:os.eventfd_write(e.load_event_fds[i],count)

def test_all_notifications_ready_without_consuming_any_signal(counter):
 e=arm(counter);assert not counter.can_reuse_dequant_source()
 notify(e,[0,1]);assert not counter.can_reuse_dequant_source()
 counter.wait_until(0);assert not counter.can_reuse_dequant_source()
 notify(e,[2]);assert counter.can_reuse_dequant_source()
 assert e.wait_remaining==[0,1,1]
 counter.wait_until(1);counter.wait_until(2)
 assert counter.can_reuse_dequant_source()
 for fd in e.load_event_fds:
  with pytest.raises(BlockingIOError):os.eventfd_read(fd)

def test_readiness_cache_is_invalidated_on_every_counter_reuse(counter):
 for task in range(18):
  e=arm(counter,task);assert not counter.can_reuse_dequant_source()
  notify(e);assert counter.can_reuse_dequant_source()
  for layer in range(3):counter.wait_until(layer)

def test_multiple_signals_stay_conservative_even_when_readable(counter):
 e=arm(counter);p=counter.consumer_index
 counter.register_task(18,p);counter.set_consumer(18)
 notify(e,count=2);assert not counter.can_reuse_dequant_source()
 for layer in range(3):counter.wait_until(layer)
 assert counter.can_reuse_dequant_source()

def test_timeout_never_turns_a_consumed_wait_count_into_readiness(counter):
 e=arm(counter);counter.wait_timeout_s=.001
 with pytest.raises(TimeoutError):counter.wait_until(0)
 notify(e);assert not counter.can_reuse_dequant_source()
 # A fenced reset can recover the protocol; this test has no DMA owner.
 counter.reset();assert counter.can_reuse_dequant_source()
 e=arm(counter,18);assert not counter.can_reuse_dequant_source()
 notify(e);assert counter.can_reuse_dequant_source()

def test_active_wait_and_invalid_descriptor_are_never_ready(counter):
 e=arm(counter);notify(e);e._source_reuse_wait_active=True
 assert not counter.can_reuse_dequant_source()
 e._source_reuse_wait_active=False;os.close(e.load_event_fds[-1])
 assert not counter.can_reuse_dequant_source()

def test_last_layer_consumed_does_not_hide_earlier_copy_notifications(counter):
 e=arm(counter);notify(e,[2]);counter.wait_until(2)
 assert counter.consumer_index==-1
 assert not counter.can_reuse_dequant_source()
 notify(e,[0,1]);assert counter.can_reuse_dequant_source()
 # The readiness query leaves the ordinary semaphore values intact.
 assert os.eventfd_read(e.load_event_fds[0])==1
 assert os.eventfd_read(e.load_event_fds[1])==1
