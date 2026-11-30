"""Same16channels and calibration data, change only quantizer granularity."""
import json,torch,numpy as np
import transformer_replication as tr
from transformers import AutoModelForCausalLM

def main():
    r=json.loads((tr.ROOT/'transformer_replication.json').read_text())
    m=AutoModelForCausalLM.from_pretrained(tr.MODEL,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval().requires_grad_(False)
    tokens=torch.from_numpy(np.load(tr.ROOT/'transformer_token_blocks.npz')['validation_cal']).cuda()
    @torch.inference_mode()
    def ce():
        vals=[]
        for x in tokens.split(2):
            z=m(x,use_cache=False).logits
            vals.append(float(torch.nn.functional.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),x[:,1:].reshape(-1))))
        return float(np.mean(vals))
    baseline=ce();rows=[]
    for old in r['channels']:
        layer,ch=old['layer'],old['channel'];b=m.model.decoder.layers[layer]
        w1=b.fc1.weight[ch].clone();w2=b.fc2.weight[:,ch].clone();bias=b.fc1.bias[ch].clone()
        delta_p=torch.cat([-w1,-bias.reshape(1),-w2]);row=dict(old)
        for mode in ['tensor','channel']:
            qw1=tr.qweight(b.fc1.weight,4,mode)[ch];qw2=tr.qweight(b.fc2.weight,4,mode)[:,ch]
            dq=torch.cat([qw1-w1,torch.zeros_like(bias.reshape(1)),qw2-w2])
            with torch.no_grad():b.fc1.weight[ch]=qw1;b.fc2.weight[:,ch]=qw2
            row['q4_'+mode]=ce()-baseline
            row['cosine_P_Q_'+mode]=float((delta_p*dq).sum()/(delta_p.norm()*dq.norm()).clamp_min(1e-20))
            row['relative_error_energy_'+mode]=float(dq.square().sum()/delta_p.square().sum())
            with torch.no_grad():b.fc1.weight[ch]=w1;b.fc2.weight[:,ch]=w2
        assert abs(row['q4_tensor']-old['q4'])<1e-5
        rows.append(row)
    result={'model':r['model'],'rows':rows,'rho_tensor':tr.rho([x['prune'] for x in rows],[x['q4_tensor'] for x in rows]),
            'rho_channel':tr.rho([x['prune'] for x in rows],[x['q4_channel'] for x in rows]),
            'protocol':'same16coupledchannels, same1020calibrationtargets, sameFPcheckpoint; quantization mode only; biasesFP inbothQ, zeroed inP'}
    (tr.ROOT/'transformer_channel_quantizer_control.json').write_text(json.dumps(result,indent=2));print(result['rho_tensor'],result['rho_channel'])

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--model-path',default=str(tr.MODEL));a=p.parse_args();tr.MODEL=Path(a.model_path)
    main()
