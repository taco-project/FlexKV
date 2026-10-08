// Experimental ROCm L2 path: SDMA signals are waited by the CPU, never by an
// AQL compute queue. Call-scoped storage survives all accepted transfers.
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <unistd.h>
#include <cerrno>

struct LayerRect { uint64_t dst, src, dpitch, spitch, width, height; int rank, layer; };
struct Search { uint32_t bdf; hsa_agent_t result; };
static hsa_status_t find_agent(hsa_agent_t a, void* ptr) {
  auto* s=static_cast<Search*>(ptr); hsa_device_type_t type;
  if(hsa_agent_get_info(a,HSA_AGENT_INFO_DEVICE,&type) || type!=HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
  uint32_t bdf=0;
  if(!hsa_agent_get_info(a,(hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID,&bdf) && bdf==s->bdf) s->result=a;
  return HSA_STATUS_SUCCESS;
}
struct Context {
  std::vector<hsa_agent_t> agents;
  std::vector<int> devices;
  std::vector<hsa_signal_t> signals;
  std::mutex mutex;
  ~Context() { for(auto s:signals) hsa_signal_destroy(s); }
};
extern "C" void* layer_hsa_create(const int* devices,int count) {
  std::unique_ptr<Context> c(new Context);
  int saved=0; if(hipGetDevice(&saved)) return nullptr;
  bool valid=true;
  for(int i=0;i<count;++i) {
    hipDeviceProp_t prop;
    if(hipSetDevice(devices[i]) || hipGetDeviceProperties(&prop,devices[i])) {valid=false;break;}
    Search s{uint32_t((prop.pciBusID<<8)|(prop.pciDeviceID<<3)),{0}};
    if(hsa_iterate_agents(find_agent,&s) || !s.result.handle) {valid=false;break;}
    c->agents.push_back(s.result);
    c->devices.push_back(devices[i]);
  }
  hipSetDevice(saved);
  return valid ? c.release() : nullptr;
}
extern "C" void layer_hsa_destroy(void* ptr) { delete static_cast<Context*>(ptr); }
static uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}
extern "C" int layer_hsa_run(void* ptr,const LayerRect* input,int count,
                             const int* fds,int ranks,int layers,
                             uint64_t* ready_ns,int fail_index) {
  auto& c=*static_cast<Context*>(ptr);
  std::lock_guard<std::mutex> lock(c.mutex);
  if(ranks!=int(c.agents.size()) || count<=0 || layers<=0) return -1;
  std::vector<LayerRect> rects(input,input+count);
  std::vector<std::vector<int>> per_rank(ranks),per_layer(layers);
  // Finish all validation, mapping and signal allocation before dispatch.
  int saved=0; if(hipGetDevice(&saved)) return -2;
  int prep_error=0;
  for(int i=0;i<count;++i) {
    auto& r=rects[i];
    if(r.rank<0 || r.rank>=ranks || r.layer<0 || r.layer>=layers || !r.width ||
       !r.height || r.width>UINT32_MAX || r.height>UINT32_MAX ||
       r.width>r.dpitch || r.width>r.spitch) {prep_error=-3;break;}
    void* mapped=nullptr;
    if(hipSetDevice(c.devices[r.rank]) || hipHostGetDevicePointer(&mapped,(void*)r.src,0)) {prep_error=-4;break;}
    r.src=(uint64_t)mapped;
    per_rank[r.rank].push_back(i); per_layer[r.layer].push_back(i);
  }
  hipSetDevice(saved);
  if(prep_error) return prep_error;
  while(int(c.signals.size())<count) {
    hsa_signal_t signal{};
    auto s=hsa_signal_create(0,0,nullptr,&signal);
    if(s) return int(s);
    c.signals.push_back(signal);
  }
  auto submitted=std::make_unique<std::atomic<int>[]>(count);
  for(int i=0;i<count;++i) {submitted[i]=0; hsa_signal_store_screlease(c.signals[i],1);}
  std::atomic<int> error{0};
  std::vector<std::thread> threads;
  threads.reserve(ranks);
  auto wait_copy=[&](int i) {
    while(hsa_signal_wait_scacquire(c.signals[i],HSA_SIGNAL_CONDITION_LT,1,
                                   1000000,HSA_WAIT_STATE_BLOCKED)>=1) {}
  };
  for(int d=0;d<ranks;++d) {
    try {
      threads.emplace_back([&,d] {
        for(int i:per_rank[d]) {
          const auto& r=rects[i];
          hsa_pitched_ptr_t src{(void*)r.src,r.spitch,r.spitch*r.height};
          hsa_pitched_ptr_t dst{(void*)r.dst,r.dpitch,r.dpitch*r.height};
          hsa_dim3_t offset{0,0,0},range{uint32_t(r.width),uint32_t(r.height),1};
          auto status=i==fail_index ? HSA_STATUS_ERROR_INVALID_ARGUMENT :
            hsa_amd_memory_async_copy_rect(&dst,&offset,&src,&offset,&range,c.agents[d],
              hsaHostToDevice,0,nullptr,c.signals[i]);
          if(status) error.store(int(status),std::memory_order_release);
          submitted[i].store(status ? -1 : 1,std::memory_order_release);
        }
        // Drain every accepted copy even if another submission failed. No
        // timeout returns storage to its owner while SDMA still references it.
        for(int i:per_rank[d]) if(submitted[i].load(std::memory_order_acquire)==1) wait_copy(i);
      });
    } catch(...) {
      error.store(-5,std::memory_order_release);
      for(int i:per_rank[d]) submitted[i].store(-1,std::memory_order_release);
    }
  }
  for(int layer=0;layer<layers;++layer) {
    bool complete=true;
    for(int i:per_layer[layer]) {
      int state;
      while((state=submitted[i].load(std::memory_order_acquire))==0) std::this_thread::yield();
      if(state<0) complete=false; else wait_copy(i);
    }
    // Stop publishing after a failure. The caller propagates this operation's
    // failure after draining; a later operation uses its own counter and IDs.
    if(!complete || error.load(std::memory_order_acquire)) break;
    ready_ns[layer]=now_ns();
    for(int rank=0;rank<ranks;++rank) {
      int fd=fds[rank*layers+layer]; if(fd<0) continue;
      uint64_t one=1; ssize_t n;
      do {n=write(fd,&one,sizeof(one));} while(n<0 && errno==EINTR);
      if(n!=sizeof(one)) {error.store(-6,std::memory_order_release);break;}
    }
    if(error.load(std::memory_order_acquire)) break;
  }
  for(auto& t:threads)t.join();
  return error.load(std::memory_order_acquire);
}
