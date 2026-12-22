// CPU model of the production runtime/transport, not a GPU or RDMA hardware test.
#include "gdr/runtime.h"
#include "gdr/transport.h"
#include "logging.h"
#include <infiniband/verbs.h>
#include <array>
#include <cassert>
#include <iostream>
#include <thread>

namespace flexkv::logging {
bool IsEnabled(Level) noexcept { return false; }
void Logf(Level, const char *, int, const char *, ...) noexcept {}
}
namespace flexkv {
// Avoid linking transfer_backend.cpp and its CUDA payload kernels.
const char *to_string(TransferBackendKind) { return "contract"; }
}
using namespace flexkv;
using namespace flexkv::gdr;

void batch_roundtrip(bool dedicated) {
  Config config;
  assert(!config.use_dedicated_gdr_thread);
  if(dedicated) config.use_dedicated_gdr_thread=true;
  config.enabled=true;config.nic_names={"fake"};config.qp_count=2;
  config.h2d.path=config.d2h.path=Path::GDR;
  Context context(config,{0});
  alignas(int64_t) std::array<unsigned char,128> host{},gpu{};
  context.register_local(0,gpu.data(),gpu.size());
  context.register_host(0,host.data(),host.size());
  int64_t id=0;
  int64_t *ptrs[]={reinterpret_cast<int64_t*>(gpu.data()),
                   reinterpret_cast<int64_t*>(gpu.data()+64)};
  RegionTransferArgs args;
  args.cpu_ptr=host.data();args.cpu_block_ids=args.gpu_block_ids=&id;
  args.num_blocks=1;args.num_layers=2;args.kv_dim=1;
  args.chunk_size_in_bytes=64;args.cpu_block_stride_in_bytes=64;
  args.cpu_layer_stride_in_bytes=64;args.cpu_kv_stride_in_bytes=64;
  args.gpu_tensor_handler=GTensorHandler(BackendType::VLLM,ptrs,2,64,64,64);
  args.is_host_to_device=true;
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  const auto caller=std::this_thread::get_id();
  bool producer_done=false,body_done=false;
  fake::enqueue(stream,[&] {
    for(size_t i=0;i<host.size();++i) host[i]=i+1;
    producer_done=true;
  });
  context.run_batch(0,stream,[&] {
    assert((std::this_thread::get_id()!=caller)==dedicated);
    assert(producer_done);
    const auto polls=fake::polls.load();
    auto layer=args;layer.num_layers=1;
    context.launch(0,layer,stream);
    layer.start_layer_id=1;
    context.launch(0,layer,stream);
    assert(fake::polls==polls && gpu.front()==0 && gpu.back()==0);
    context.fence(0,stream); // Layer-ready boundary drains the deferred writes.
    assert(gpu==host);
    body_done=true;
  });
  assert(body_done && gpu==host); // Both dispatch paths return synchronously.

  gpu.fill(0);
  bool caught=false;
  try {
    context.run_batch(0,stream,[&] {
      context.launch(0,args,stream);
      auto invalid=args;invalid.cpu_block_stride_in_bytes=-1;
      context.launch(0,invalid,stream);
    });
  } catch(const std::invalid_argument &) { caught=true; }
  assert(caught && gpu==host); // Propagate the error after draining earlier work.

  // A later batch still works, orders its producer, and drains D2H on return.
  fake::enqueue(stream,[&] { for(auto &value:gpu) value^=0x37; });
  host.fill(0);
  args.is_host_to_device=false;
  context.run_batch(0,stream,[&] { context.launch(0,args,stream); });
  assert(host==gpu);
  for(size_t i=0;i<host.size();++i) assert(host[i]==((i+1)^0x37));
  context.drain();
  cudaStreamDestroy(stream);
}

void init_failure_policy() {
  Config config;
  config.enabled=true;config.nic_names={"fake"};
  config.h2d.path=config.d2h.path=Path::GDR;
  config.d2h.fallback_on_init_failure=false;
  Context context(config,{0});
  char buffer[64]{};
  fake::mr_fail=true;
  bool caught=false;
  try { context.register_local(0,buffer,sizeof(buffer)); }
  catch(const std::runtime_error &error) {
    caught=true;
    context.fail_init(0,error.what());
  }
  fake::mr_fail=false;
  assert(caught);
  int64_t id=0;
  RegionTransferArgs args;
  args.num_blocks=args.num_layers=1;args.chunk_size_in_bytes=64;
  args.cpu_block_ids=args.gpu_block_ids=&id;
  args.is_host_to_device=true;
  assert(context.select(0,args,TransferBackendKind::COPY_ENGINE)==TransferBackendKind::COPY_ENGINE);
  args.is_host_to_device=false;
  caught=false;
  try { context.select(0,args,TransferBackendKind::COPY_ENGINE); }
  catch(const std::runtime_error &) { caught=true; }
  assert(caught);
}

#ifdef FLEXKV_GDR_MAPPED
void mapped_alias_roundtrip() {
  std::array<unsigned char,64> device{},mapped{},host;
  host.fill(23);
  fake::mapped_device=device.data();fake::mapped_alias=mapped.data();
  {
    Transport transport(0,1,"fake",false);
    transport.register_device(device.data(),device.size());
    transport.register_host(host.data(),host.size());
    assert(transport.gpu_address(device.data(),device.size())==
           reinterpret_cast<uintptr_t>(mapped.data()));
    transport.transfer({{host.data(),device.data(),host.size()}},true);
    assert(mapped==host && device.front()==0);
    assert(transport.stats().flush_reads==1);
    host.fill(0);
    transport.transfer({{host.data(),device.data(),host.size()}},false);
    assert(host==mapped && host.front()==23);
  }
  fake::mapped_device=fake::mapped_alias=nullptr;
}
#endif

int main() {
  batch_roundtrip(false); // Keep the actual default; do not force the worker on.
  batch_roundtrip(true);
  init_failure_policy();
#ifdef FLEXKV_GDR_MAPPED
  mapped_alias_roundtrip();
#endif
  assert(fake::device_allocs==0 && fake::cuda_copies==0);
  std::cout<<"CPU GDR contracts passed (inline/dedicated, roundtrip, init failure)\n";
}
