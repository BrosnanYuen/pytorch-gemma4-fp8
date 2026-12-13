import os, torch, time
d='cuda:0'; M=1024
def bench(f,it=15,w=4):
    for _ in range(w): f()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(it): f()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/it
print(' torch', torch.__version__, '| HIPBLASLT pref:', os.environ.get('TORCH_BLAS_PREFER_HIPBLASLT','default'),
      '| TunableOp:', os.environ.get('PYTORCH_TUNABLEOP_ENABLED','off'))
tot=0
for name,N,K in [('gate',15360,3840),('down',3840,15360),('q',4096,3840)]:
    x=torch.randn(M,K,device=d,dtype=torch.bfloat16); w=torch.randn(N,K,device=d,dtype=torch.bfloat16)/K**0.5
    t=bench(lambda: torch.nn.functional.linear(x,w)); tot+=t
    print(f'  bf16 {name:5s} {N}x{K}: {t*1e3:7.3f} ms')
print(f'  TOTAL 3 projs: {tot*1e3:.2f} ms')
