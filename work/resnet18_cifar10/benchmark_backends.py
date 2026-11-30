"""Choose a training backend by synthetic throughput, never by test accuracy."""
import gc,time,contextlib
import torch
import torch.nn.functional as F
from .common import configure,event,atomic_json,WORK
from .model import build

def main():
    configure(2);rows=[]
    modes=[('fp16_nhwc_tf32',torch.float16,True,False,torch.channels_last),
        ('fp16_nhwc_autotune',torch.float16,False,True,torch.channels_last),
        ('fp16_nchw',torch.float16,False,False,torch.contiguous_format),
        ('bf16_nhwc',torch.bfloat16,False,False,torch.channels_last),
        ('fp32_nhwc_tf32_autotune',None,True,True,torch.channels_last)]
    for name,dtype,tf32,bench,layout in modes:
        torch.backends.cudnn.allow_tf32=tf32;torch.backends.cuda.matmul.allow_tf32=tf32;torch.backends.cudnn.benchmark=bench
        m=build().cuda().to(memory_format=layout).train();opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9)
        scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
        x=torch.randn(32,3,32,32,device='cuda').contiguous(memory_format=layout);y=torch.randint(10,(32,),device='cuda')
        event('backend benchmark',name=name,cudnn_version=torch.backends.cudnn.version(),cudnn_enabled=torch.backends.cudnn.enabled)
        times=[]
        for i in range(5):
            torch.cuda.synchronize();t=time.perf_counter();opt.zero_grad(set_to_none=True)
            with (torch.autocast('cuda',dtype=dtype) if dtype is not None else contextlib.nullcontext()):loss=F.cross_entropy(m(x),y)
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();torch.cuda.synchronize();times.append(time.perf_counter()-t)
        row={'name':name,'seconds':sum(times[2:])/3,'images_per_second':32/(sum(times[2:])/3)};rows.append(row);event('backend measured',**row)
        del m,opt,scaler,x,y,loss;gc.collect();torch.cuda.empty_cache()
    atomic_json(WORK/'backend_throughput.json',rows)

if __name__=='__main__':main()
