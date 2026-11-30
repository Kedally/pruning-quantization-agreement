"""Exact finite-space joint budgets for the trained-model revision.

Run only after common.py and the requested checkpoint are available:
  python budget.py --dataset mnist --arch plain --seed 0
  python budget.py --all

Selection uses first 512 calibration examples only; the official test split is
never used to choose a configuration. No integer-kernel speedup is claimed.
The exhaustive optimum is limited to 81 {2,4,8}-bit assignments of four tensors.
"""
from __future__ import annotations
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LAYERS = ('conv1', 'conv2', 'conv3', 'fc')
BITS = (2, 4, 8)
CAL_LIMIT = 512
MAGIC = b'PQCMP001'


def module(model, name):
    return dict(model.named_modules())[name]


@torch.inference_mode()
def predict_metrics(model, xy, batch_size=512):
    model.eval()
    x, y = xy
    device = next(model.parameters()).device
    losses, correct = [], []
    for start in range(0, len(x), batch_size):
        logits = model(x[start:start+batch_size].to(device))
        target = y[start:start+batch_size].to(device)
        losses.append(F.cross_entropy(logits, target, reduction='none').cpu().numpy())
        correct.append((logits.argmax(1) == target).cpu().numpy())
    loss = np.concatenate(losses).astype(np.float64)
    cor = np.concatenate(correct).astype(np.uint8)
    return {'loss': float(loss.mean()), 'acc': float(cor.mean()), 'n': len(loss)}, loss, cor


@torch.inference_mode()
def quantize_weight(w, bits):
    qmax = 2**(bits-1)-1
    # Stored and used scale is float32, so packet decoding exactly matches scoring.
    scale = np.float32(float(w.abs().max())/qmax)
    if scale == 0:
        scale = np.float32(1.)
    codes = torch.clamp(torch.round(w/float(scale)), -qmax, qmax).to(torch.int16)
    reconstructed = codes.to(w.dtype)*float(scale)
    return reconstructed, codes.cpu().numpy(), scale


def pack_codes(codes, bits):
    if not 2 <= bits <= 8:
        raise ValueError('Supported bit widths are 2 through 8.')
    qmax = 2**(bits-1)-1
    unsigned = (codes.reshape(-1).astype(np.int16)+qmax).astype(np.uint8)
    bitstream=((unsigned[:,None] >> np.arange(bits,dtype=np.uint8)) & 1).reshape(-1)
    return np.packbits(bitstream,bitorder='little').tobytes()


def unpack_codes(payload, count, bits):
    if not 2 <= bits <= 8:
        raise ValueError('Supported bit widths are 2 through 8.')
    packed = np.frombuffer(payload, dtype=np.uint8)
    bitstream=np.unpackbits(packed,bitorder='little')[:count*bits].reshape(count,bits)
    unsigned=np.sum(bitstream.astype(np.int16)*(1<<np.arange(bits,dtype=np.int16)),axis=1)
    return unsigned-(2**(bits-1)-1)


class PackedFormat:
    """Self-describing storage: header, float32 scales, packed weights, FP state.

    Header includes shape/dtype/name/bitwidth descriptors. The legal bitwidths
    are all one digit, so its length is constant across the 81 assignments. Extra
    state includes biases and any surviving BN buffers; no tensor is omitted.
    """
    def __init__(self, model, identity):
        self.state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        self.weight_names = [name+'.weight' for name in LAYERS]
        self.extra_names = [name for name in self.state if name not in self.weight_names]
        self.identity = identity
        self.counts = [self.state[name].numel() for name in self.weight_names]
        self.extra_bytes = sum(self.state[name].numpy().nbytes for name in self.extra_names)

    def metadata(self, config):
        data = {'version':1, 'identity':self.identity,
                'encoding':'unsigned code = signed integer + (2^(b-1)-1); low-bit-first; little endian',
                'weights':[{'name':name,'shape':list(self.state[name].shape),'bits':int(bits),
                            'scale_dtype':'<f4'} for name,bits in zip(self.weight_names,config)],
                'uncompressed':[{'name':name,'shape':list(self.state[name].shape),
                                 'dtype':self.state[name].numpy().dtype.str}
                                for name in self.extra_names]}
        return json.dumps(data, sort_keys=True, separators=(',',':')).encode('utf-8')

    def cost(self, config):
        header = len(MAGIC)+4+len(self.metadata(config))
        payload = sum(math.ceil(n*bits/8) for n,bits in zip(self.counts,config))
        return {'total':header+payload+4*len(LAYERS)+self.extra_bytes,
                'header':header, 'packed_weights':payload,
                'scales':4*len(LAYERS), 'uncompressed_state':self.extra_bytes}

    def write(self, path, config, quantized):
        metadata = self.metadata(config)
        with open(path,'wb') as stream:
            stream.write(MAGIC); stream.write(struct.pack('<I',len(metadata))); stream.write(metadata)
            for name,bits in zip(LAYERS,config):
                _,codes,scale = quantized[name][bits]
                stream.write(struct.pack('<f',float(scale)))
                stream.write(pack_codes(codes,bits))
            for name in self.extra_names:
                stream.write(self.state[name].contiguous().numpy().tobytes())
        assert path.stat().st_size == self.cost(config)['total']

    @staticmethod
    def decode(path, template):
        result=copy.deepcopy(template)
        state=result.state_dict()
        with open(path,'rb') as stream:
            assert stream.read(8)==MAGIC
            length=struct.unpack('<I',stream.read(4))[0]
            metadata=json.loads(stream.read(length))
            for info in metadata['weights']:
                scale=struct.unpack('<f',stream.read(4))[0]
                count=int(np.prod(info['shape'])); bits=info['bits']
                count_bytes=math.ceil(count*bits/8)
                values=unpack_codes(stream.read(count_bytes),count,bits).astype(np.float32)*np.float32(scale)
                state[info['name']].copy_(torch.from_numpy(values.reshape(info['shape'])).to(state[info['name']].device))
            for info in metadata['uncompressed']:
                count=int(np.prod(info['shape'])); dtype=np.dtype(info['dtype'])
                values=np.frombuffer(stream.read(count*dtype.itemsize),dtype=dtype).copy().reshape(info['shape'])
                state[info['name']].copy_(torch.from_numpy(values).to(state[info['name']].device))
            assert stream.read()==b''
        result.load_state_dict(state)
        return result.eval()


@torch.inference_mode()
def apply_config(model, quantized, config):
    for name,bits in zip(LAYERS,config):
        module(model,name).weight.copy_(quantized[name][bits][0])


@torch.inference_mode()
def mask_hidden(model, base, removed):
    model.load_state_dict(base)
    conv=module(model,'conv2')
    idx=torch.as_tensor(removed,device=conv.weight.device,dtype=torch.long)
    conv.weight[idx]=0
    if conv.bias is not None:
        conv.bias[idx]=0


@torch.inference_mode()
def physically_prune_hidden(model, removed):
    """Remove internal conv2 outputs and matching conv3 inputs; residual width stays.

    Requires BN already folded. The producer is followed by ReLU, so zero producer
    weight and bias corresponds exactly to a zero activation before the consumer.
    """
    result=copy.deepcopy(model)
    for name in ('bn1','bn2','bn3'):
        if hasattr(result,name) and isinstance(getattr(result,name),nn.modules.batchnorm._BatchNorm):
            raise ValueError('Physical pruning requires a model with folded BatchNorm.')
    producer=module(result,'conv2'); consumer=module(result,'conv3')
    assert producer.groups==consumer.groups==1
    keep=[i for i in range(producer.out_channels) if i not in removed]
    device=producer.weight.device
    newp=nn.Conv2d(producer.in_channels,len(keep),producer.kernel_size,
                  stride=producer.stride,padding=producer.padding,dilation=producer.dilation,
                  bias=producer.bias is not None,padding_mode=producer.padding_mode).to(device)
    newc=nn.Conv2d(len(keep),consumer.out_channels,consumer.kernel_size,
                  stride=consumer.stride,padding=consumer.padding,dilation=consumer.dilation,
                  bias=consumer.bias is not None,padding_mode=consumer.padding_mode).to(device)
    newp.weight.copy_(producer.weight[keep]); newc.weight.copy_(consumer.weight[:,keep])
    if producer.bias is not None:newp.bias.copy_(producer.bias[keep])
    if consumer.bias is not None:newc.bias.copy_(consumer.bias)
    result.conv2=newp; result.conv3=newc
    return result.eval()


def run_one(dataset,arch,seed):
    existing=HERE/f'budget_results_{dataset}_{arch}_{seed}.json'
    if existing.exists():return json.loads(existing.read_text())
    from common import get_data,load_model,evaluate
    start_time=time.time()
    data=get_data(dataset)
    cal=tuple(a[:CAL_LIMIT] for a in data['cal'])
    model=load_model(dataset,arch,seed,folded=True).eval()
    base={name:t.detach().clone() for name,t in model.state_dict().items()}
    baseline_cal=evaluate(model,cal)
    baseline_test,test_loss,test_correct=predict_metrics(model,data['test'])
    raw_arrays={'baseline_loss':test_loss,'baseline_correct':test_correct}
    quantized={name:{bits:quantize_weight(module(model,name).weight,bits) for bits in BITS} for name in LAYERS}
    packing=PackedFormat(model,{'dataset':dataset,'architecture':arch,'training_seed':seed})
    isolated={}; pruning={}
    with torch.inference_mode():
        for name in LAYERS:
            isolated[name]={}
            for bits in BITS:
                model.load_state_dict(base)
                module(model,name).weight.copy_(quantized[name][bits][0])
                metrics=evaluate(model,cal)
                isolated[name][bits]=metrics['loss']-baseline_cal['loss']
            model.load_state_dict(base)
            module(model,name).weight.zero_()
            metrics=evaluate(model,cal)
            pruning[name]={'signed_loss_increment':metrics['loss']-baseline_cal['loss'],
                           'weight_count':module(model,name).weight.numel()}
    model.load_state_dict(base)
    allocations=[]
    for config in itertools.product(BITS,repeat=len(LAYERS)):
        apply_config(model,quantized,config)
        metrics=evaluate(model,cal)
        single_sum=sum(isolated[name][bits] for name,bits in zip(LAYERS,config))
        p=[max(0.,pruning[name]['signed_loss_increment']) for name in LAYERS]
        attenuation=[2.**(-2*bits) for bits in config]
        row={'bits':list(config),'cost_bytes':packing.cost(config),
             'cal_loss':float(metrics['loss']),'cal_acc':float(metrics['acc']),
             'cal_delta_loss':float(metrics['loss']-baseline_cal['loss']),
             'additive_predicted_delta':float(single_sum),
             'joint_interaction_residual':float(metrics['loss']-baseline_cal['loss']-single_sum),
             'pruning_proxy_raw':float(sum(v*a for v,a in zip(p,attenuation))),
             'pruning_proxy_layer_mean':float(sum((1. if v>0 else 0.)*a for v,a in zip(p,attenuation))),
             'pruning_proxy_per_weight':float(sum(v*a/pruning[name]['weight_count'] for name,v,a in zip(LAYERS,p,attenuation)))}
        allocations.append(row)
    by_config={tuple(row['bits']):row for row in allocations}
    overhead=packing.cost((4,4,4,4))
    budget4=overhead['total']
    budget6=overhead['header']+overhead['scales']+overhead['uncompressed_state']+sum(math.ceil(n*6/8) for n in packing.counts)
    test_cache={}
    selected=[]
    selectors={'joint_calibration_optimum':'cal_loss','additive_action_aware':'additive_predicted_delta',
               'pruning_raw_reuse':'pruning_proxy_raw','pruning_layer_mean_reuse':'pruning_proxy_layer_mean',
               'pruning_per_weight_reuse':'pruning_proxy_per_weight'}
    def test_config(config):
        config=tuple(config)
        if config not in test_cache:
            apply_config(model,quantized,config)
            met,loss,correct=predict_metrics(model,data['test'])
            test_cache[config]=met
            name='bits_'+'_'.join(map(str,config))
            raw_arrays[name+'_loss']=loss; raw_arrays[name+'_correct']=correct
        return test_cache[config]
    # Deterministic tie-break: lower score, lower byte count, lexicographic bits.
    for budget_label,budget in [('weight_equivalent_4bit',budget4),('weight_equivalent_6bit',budget6)]:
        feasible=[r for r in allocations if r['cost_bytes']['total']<=budget]
        oracle=min(feasible,key=lambda r:(r['cal_loss'],r['cost_bytes']['total'],r['bits']))
        oracle_test=test_config(oracle['bits'])
        chosen={name:min(feasible,key=lambda r:(r[key],r['cost_bytes']['total'],r['bits']))
                for name,key in selectors.items()}
        chosen['uniform_4bit']=by_config[(4,4,4,4)]
        for method,row in chosen.items():
            met=test_config(row['bits'])
            selected.append({'budget_label':budget_label,'budget_bytes':budget,'method':method,
                             'bits':row['bits'],'cost_bytes':row['cost_bytes']['total'],
                             'unused_budget_bytes':budget-row['cost_bytes']['total'],
                             'feasible_assignments':len(feasible),'cal_loss':row['cal_loss'],
                             'test_loss':met['loss'],'test_acc':met['acc'],
                             'test_delta_loss':met['loss']-baseline_test['loss'],
                             'test_accuracy_change_pp':100*(met['acc']-baseline_test['acc']),
                             'cal_excess_vs_joint_optimum':row['cal_loss']-oracle['cal_loss'],
                             'test_loss_difference_vs_cal_optimum':met['loss']-oracle_test['loss'],
                             'joint_interaction_residual':row['joint_interaction_residual']})
    # Save real bit-packed bytes and check decoding against the actual scored model.
    artifact_dir=HERE/'budget_artifacts'; artifact_dir.mkdir(exist_ok=True)
    prefix=f'{dataset}_{arch}_{seed}'
    winner=next(r for r in selected if r['budget_label']=='weight_equivalent_4bit' and r['method']=='joint_calibration_optimum')
    packet=artifact_dir/(prefix+'.pqc')
    packing.write(packet,tuple(winner['bits']),quantized)
    apply_config(model,quantized,winner['bits'])
    decoded=packing.decode(packet,model)
    with torch.inference_mode():
        xt=cal[0].to(next(model.parameters()).device)
        logit_diff=float((model(xt)-decoded(xt)).abs().max())
    assert logit_diff<1e-6
    del decoded
    # Exact structural hidden-channel subproblem: 28 masks at equal architecture cost.
    model.load_state_dict(base)
    channels=module(model,'conv2').out_channels
    assert channels==8, f'Protocol assumes 8 internal channels, found {channels}'
    single_channel=[]
    for channel in range(channels):
        mask_hidden(model,base,[channel]); met=evaluate(model,cal)
        single_channel.append(met['loss']-baseline_cal['loss'])
    masks=[]
    for removed in itertools.combinations(range(channels),2):
        mask_hidden(model,base,removed); met=evaluate(model,cal)
        predicted=sum(single_channel[i] for i in removed)
        masks.append({'removed':list(removed),'cal_loss':met['loss'],'cal_acc':met['acc'],
                      'additive_predicted_delta':predicted,
                      'joint_interaction_residual':met['loss']-baseline_cal['loss']-predicted})
    oracle_mask=min(masks,key=lambda r:(r['cal_loss'],r['removed']))
    additive_mask=min(masks,key=lambda r:(r['additive_predicted_delta'],r['removed']))
    pruning_selected=[]; physical=None
    for method,row in [('joint_calibration_optimum',oracle_mask),('additive_channel',additive_mask)]:
        mask_hidden(model,base,row['removed'])
        met,loss,correct=predict_metrics(model,data['test'])
        raw_arrays['prune_'+method+'_loss']=loss;raw_arrays['prune_'+method+'_correct']=correct
        pruning_selected.append({'method':method,**row,'test_loss':met['loss'],'test_acc':met['acc'],
                                 'test_delta_loss':met['loss']-baseline_test['loss'],
                                 'test_accuracy_change_pp':100*(met['acc']-baseline_test['acc'])})
        if method=='joint_calibration_optimum':
            small=physically_prune_hidden(model,row['removed'])
            with torch.inference_mode():
                diff=float((model(xt)-small(xt)).abs().max())
                assert torch.allclose(model(xt),small(xt),atol=2e-5,rtol=2e-5)
            small_path=artifact_dir/(prefix+'_structured.pt')
            torch.save({'state_dict':{k:v.cpu() for k,v in small.state_dict().items()},
                        'removed_hidden_channels':row['removed'],
                        'dataset':dataset,'architecture':arch,'seed':seed},small_path)
            physical={'removed':row['removed'],'dense_parameters':sum(p.numel() for p in model.parameters()),
                      'pruned_parameters':sum(p.numel() for p in small.parameters()),
                      'dense_tensor_state_bytes':sum(t.numel()*t.element_size() for t in base.values()),
                      'pruned_tensor_state_bytes':sum(t.numel()*t.element_size() for t in small.state_dict().values()),
                      'torch_container_bytes':small_path.stat().st_size,'cal_logits_max_abs_difference':diff,
                      'file':str(small_path.relative_to(HERE))}
            del small
    result={'protocol':{'selection_split':'first 512 held-out calibration examples; no test tuning',
                        'test_split':'complete official test split',
                        'weight_layers':list(LAYERS),'bit_options':list(BITS),
                        'search_space_size':81,'quantizer':'symmetric nearest, per-tensor FP32 maxabs scale, biases and all other state retained',
                        'allocation_budget':'serialized self-describing packed bytes incl scale, biases, untouched state and header',
                        'pruning_score':'max(0, signed calibration CE increase after zeroing layer weight tensor only); bias retained',
                        'pruning_reuse':'sum_l P_l * 2^(-2*b_l), heuristic expected error decay',
                        'layer_mean_reuse':'at one whole-layer candidate per layer, P_l/own-layer-mean is 1 for P_l>0, 0 otherwise',
                        'per_weight_reuse':'separate size normalization P_l / nweights_l; not literal layer-mean normalization',
                        'structured_search':'all 28 choices of two hidden conv2 channels; zero producer weight+bias; remove matching conv3 inputs',
                        'optimality_scope':'only finite listed calibration search spaces; not optimal on test or over arbitrary masks',
                        'execution':'floating-point kernels on dequantized weights; no integer speed claim'},
            'dataset':dataset,'architecture':arch,'seed':seed,
            'baseline_cal':baseline_cal,'baseline_test':baseline_test,'isolated_quantization_delta':isolated,
            'whole_layer_pruning':pruning,'allocations':allocations,'selected':selected,
            'structured_single_channel_delta':single_channel,'structured_masks':masks,
            'structured_selected':pruning_selected,'physical_pruning':physical,
            'packed_artifact':{'file':str(packet.relative_to(HERE)),'bytes':packet.stat().st_size,
                               'decoded_logits_max_abs_difference':logit_diff},
            'runtime_seconds':time.time()-start_time,
            'software':{'torch':torch.__version__,'numpy':np.__version__}}
    (HERE/('budget_results_'+prefix+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.savez_compressed(HERE/('budget_test_predictions_'+prefix+'.npz'),**raw_arrays)
    print(json.dumps({'completed':prefix,'baseline':baseline_test,'packed_bytes':packet.stat().st_size,
                      'time_seconds':result['runtime_seconds']}),flush=True)
    for row in selected:
        print(row['budget_label'],row['method'],row['bits'],round(row['test_loss'],6),round(row['test_acc'],5),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=['mnist','fashion'],default='mnist')
    parser.add_argument('--arch',choices=['plain','residual'],default='plain')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--all',action='store_true')
    args=parser.parse_args()
    if args.all:
        for dataset,arch,seed in itertools.product(['mnist','fashion'],['plain','residual'],range(5)):
            run_one(dataset,arch,seed)
    else:
        run_one(args.dataset,args.arch,args.seed)


if __name__=='__main__':main()
