"""NVRTC adapter. Launch on PyTorch's stream and keep all storage in its allocator."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import torch

PTR=ct.c_void_p
BASE=Path(__file__).parent
TIMINGS=("T0_simultaneous","T1_hierarchical_seq","T2_peer_staggered")
DIAGNOSTICS=("simultaneous_collision_rate","miscoordination_rate","policy_entropy_mean",
             "fuse_trigger_rate","mask_rate","lock_rate","exit_rate","contact_only",
             "full_content","wrong_source","honest_rate","flow_value")


def checked(status):
    if status:
        raise RuntimeError(f"CUDA status {status}")


@lru_cache(maxsize=12)
def compile_graph(source):
    torch.cuda.init()
    torch.empty(1,device="cuda")
    directory=Path(torch.__file__).parent/"lib"
    dll=next(directory.glob("nvrtc64_*_0.dll"),"libnvrtc.so")
    rtc=ct.CDLL(str(dll))
    driver=ct.CDLL("nvcuda.dll" if hasattr(ct,"WinDLL") else "libcuda.so.1")
    prog=PTR()
    checked(rtc.nvrtcCreateProgram(ct.byref(prog),source.encode(),b"graph.cu",0,None,None))
    arch="".join(map(str,torch.cuda.get_device_capability()))
    opts=(ct.c_char_p*2)(b"--std=c++17",f"--gpu-architecture=compute_{arch}".encode())
    size=ct.c_size_t()
    try:
        if rtc.nvrtcCompileProgram(prog,len(opts),opts):
            rtc.nvrtcGetProgramLogSize(prog,ct.byref(size))
            buf=ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog,buf)
            raise RuntimeError(buf.value.decode())
        checked(rtc.nvrtcGetPTXSize(prog,ct.byref(size)))
        buf=ct.create_string_buffer(size.value)
        checked(rtc.nvrtcGetPTX(prog,buf))
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))
    module,fn=PTR(),PTR()
    checked(driver.cuModuleLoadData(ct.byref(module),buf))
    checked(driver.cuModuleGetFunction(ct.byref(fn),module,b"simulate"))
    def launch(n,*args):
        values=[PTR(a.data_ptr()) if torch.is_tensor(a) else ct.c_uint(int(a)) for a in args]
        refs=(PTR*len(values))(*(ct.addressof(a) for a in values))
        checked(driver.cuLaunchKernel(fn,(n+127)//128,1,1,128,1,1,0,
            PTR(torch.cuda.current_stream().cuda_stream),refs,None))
    return launch


def graph_source(spec):
    defines={"PLAYERS":len(spec.sharing),"PERIODS":spec.horizon,"GROUPS":len(spec.groups),
             "METRICS":len(spec.metrics),"KEYS":len(spec.groups)*spec.horizon*24}
    header="".join(f"#define {k} {v}\n" for k,v in defines.items())
    params="struct Params {\n"+"".join(f"float {k};\n" for k in spec.parameters)+"};\n"
    return header+params+(BASE/"graph_ops.cuh").read_text()+spec.device_rules+'''
extern "C" __global__ void simulate(const Params *params,const float *matrices,
        const float *pi,float *results,int *keys,unsigned n,unsigned configs,
        unsigned seed,unsigned replay){
    unsigned idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n*(replay?6:1)) return;
    unsigned row=idx%n, cfg=row%configs;
    Draw rng{mix32(seed+row*0x632be59bu)};
    int p=int(rng(0)*PLAYERS),t=int(rng(1)*PERIODS);
    int chosen=replay?int(idx/n)-1:-1;
    Stats stats={};
    int visited=0;
    float score=play(params[cfg],matrices+cfg*PLAYERS*(PLAYERS-1)*48,
                     pi+cfg*KEYS*5,rng,p,t,chosen,visited,stats,replay);
    if(replay){
        results[idx]=score;
        if(idx<n) keys[row]=cfg*KEYS+visited;
    }else{
        for(int j=0;j<METRICS;j++) results[j*n+row]=stats.v[j];
    }
}
'''
