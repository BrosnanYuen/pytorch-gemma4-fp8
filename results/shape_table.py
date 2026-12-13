import sys, time, torch
sys.path.insert(0,'src'); import fp8_linear as FL, torch.nn.functional as F
d='cuda:0'; M=1024; torch.manual_seed(0)
FL.set_options(fast_accum=True, scale_mode='tensor', w_scale_mode='tensor', pow2=True, single_copy=False)
def bench(f,it=30,w=6):
    for _ in range(w): f()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(it): f()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/it
SH=[('q_proj',4096,3840),('k_proj',2048,3840),('v_proj',2048,3840),('o_proj',3840,4096),
    ('gate_proj',15360,3840),('up_proj',15360,3840),('down_proj',3840,15360)]
print(f"{'proj':10s} {'N':>6s} {'K':>6s} {'bf16 ms':>8s} {'fp8 ms':>8s} {'speedup':>8s} {'bf16 TF':>8s} {'fp8 TF':>8s}")
tb=tf=0.0
for n,N,K in SH:
    x=torch.randn(M,K,device=d,dtype=torch.bfloat16); w=torch.randn(N,K,device=d,dtype=torch.bfloat16)/K**0.5
    wq,sw,wq_kn,swk=FL.quantize_weight(w)
    s=(x.abs().amax().float().clamp_min(1e-8)/448.); s=torch.pow(2.,torch.ceil(torch.log2(s))).reshape(1,1)
    x8=(x*(1./s).to(x.dtype)).to(torch.float8_e4m3fn)
    t_b=bench(lambda: F.linear(x,w))
    t_f=bench(lambda: torch._scaled_mm(x8,wq.t(),scale_a=s,scale_b=sw.reshape(1,1),out_dtype=torch.bfloat16,use_fast_accum=True))
    fl=2*M*N*K; tb+=t_b; tf+=t_f
    print(f"{n:10s} {N:6d} {K:6d} {t_b*1e3:8.3f} {t_f*1e3:8.3f} {t_b/t_f:7.2f}x {fl/t_b/1e12:8.1f} {fl/t_f/1e12:8.1f}")
    del x,w,wq,wq_kn,x8; torch.cuda.empty_cache()
print(f"\none layer (7 projs): bf16 {tb*1e3:.3f} ms -> fp8 gemm {tf*1e3:.3f} ms = {tb/tf:.2f}x")
print(f"x48 layers: {tb*48*1e3:.0f} ms -> {tf*48*1e3:.0f} ms")
print(f"Amdahl at a 52.5% GEMM share: {1/(1-0.525+0.525/(tb/tf)):.3f}x")
