"""Synthetic throughput/memory checks, never reported as model accuracy."""
import time,gc
import torch
import torch.nn.functional as F
from .common import configure,event,atomic_json,WORK
from .model import build

def main():
    configure(2);rows=[]
    for batch in [32,64,128]:
        m=build().cuda().to(memory_format=torch.channels_last).train()
        opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9,weight_decay=5e-4)
        scaler=torch.amp.GradScaler('cuda');x=torch.randn(batch,3,32,32,device='cuda').contiguous(memory_format=torch.channels_last);y=torch.randint(10,(batch,),device='cuda')
        torch.cuda.reset_peak_memory_stats();event('benchmark starting',batch=batch)
        times=[]
        for step in range(8):
            torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):loss=F.cross_entropy(m(x),y)
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            event('benchmark step',batch=batch,step=step,seconds=times[-1],allocated_MB=torch.cuda.memory_allocated()/2**20,reserved_MB=torch.cuda.memory_reserved()/2**20)
        row={'batch':batch,'seconds_per_step':sum(times[3:])/5,'images_per_second':batch/(sum(times[3:])/5),'peak_MB':torch.cuda.max_memory_allocated()/2**20}
        rows.append(row);del m,opt,scaler,x,y,loss;gc.collect();torch.cuda.empty_cache()
    atomic_json(WORK/'training_throughput.json',rows)

if __name__=='__main__':main()
