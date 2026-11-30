"""Explain tensor/channel quantization differences through measured weight ranges.
Weight-only diagnostics; no extra training or test fitting.
"""
from pathlib import Path
import json,torch
ROOT=Path(__file__).parent;torch.set_num_threads(2)
MODEL=Path('C:/Users/gengxi/Documents/Codex/2026-11-14/https-chatgpt-com-s-t-6af83fc41a4c8191a5800cee2dab0ca4/work/hf-cache/hub/models--facebook--opt-125m/snapshots/27dcfa74d334bc871f3234de431e71c6eeba5dd6/pytorch_model.bin')
def main(path):
    state=torch.load(path,map_location='cpu',weights_only=True);rows=[]
    for key,value in state.items():
        if not(key.endswith('fc1.weight') or key.endswith('fc2.weight')):continue
        w=value.float();mx=w.abs().max();cmx=w.abs().amax(1,keepdim=True);s=mx/7;cs=cmx.clamp_min(1e-12)/7
        qt=(w/s).round().clamp(-7,7)*s;qc=(w/cs).round().clamp(-7,7)*cs
        rows.append({'tensor':key,'max_abs':float(mx),'median_channel_max_abs':float(cmx.median()),
         'max_to_median_channel_max':float(mx/cmx.median()),'tensor_q4_mse':float(((qt-w)**2).mean()),
         'channel_q4_mse':float(((qc-w)**2).mean()),'tensor_q4_zero_fraction':float((qt==0).float().mean()),
         'channel_q4_zero_fraction':float((qc==0).float().mean())})
    (ROOT/'transformer_weight_stats.json').write_text(json.dumps({'rows':rows,'scope':'descriptive weight error statistics, not a proof of loss causality'},indent=2))
    print('weight stats',len(rows),'max range ratio',max(x['max_to_median_channel_max'] for x in rows))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default=str(MODEL));a=p.parse_args();main(a.checkpoint)
