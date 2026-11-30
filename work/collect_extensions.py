"""Collect English machine-readable experiment outputs; do not modify papers."""
from pathlib import Path
import json, zipfile, math
import numpy as np
ROOT=Path(__file__).parent.parent;R=ROOT/'work'/'revision';OUT=ROOT/'outputs'
t=json.loads((R/'transformer_replication.json').read_text())
c=json.loads((R/'transformer_channel_quantizer_control.json').read_text())
assert len(t['allocations'])==220 and len({tuple(x['high8_blocks']) for x in t['allocations']})==220
assert t['protocol']['ranking_cal_blocks']==t['protocol']['allocation_cal_blocks']==4
n=sum(x['elements'] for x in t['tensors'])
cost={'MLP_weight_elements':n,'tensor4_payload_and_FP32_scales_bytes':n//2+24*4,
      'mixed_9blocks4bit_3blocks8bit_payload_and_FP32_scales_bytes':n//12*9//2+n//12*3+24*4,
      'channel4_payload_and_FP32_scales_bytes':n//2+12*(3072+768)*4,
      'scope':'analytical MLP payload+scales only; same unchanged FP tensors excluded; unlike CNN packets, these transformer bytes are not an actual serialized file'}
assert cost['channel4_payload_and_FP32_scales_bytes']<cost['mixed_9blocks4bit_3blocks8bit_payload_and_FP32_scales_bytes']
(R/'transformer_cost_audit.json').write_text(json.dumps(cost,indent=2))
native=[json.loads(p.read_text()) for p in sorted(R.glob('native_execution_*.json'))]
cal=[json.loads(p.read_text()) for p in sorted(R.glob('calibration_sensitivity_*.json'))]
assert len(native)==4 and len(cal)==20 and all(len(z['rows'])==180 for z in cal)
summary={'native_execution':[], 'calibration_sampling':[], 'transformer':{k:t[k] for k in ['model','model_revision','baseline_test','global_quantization','selected','tensor_rho_P_Q4','channel_rho_P_Q4','protocol']},'transformer_same_channel_control':{k:c[k] for k in ['rho_tensor','rho_channel','protocol']},'transformer_cost_audit':cost}
for z in native:
    summary['native_execution'].append({'dataset':z['dataset'],'arch':z['arch'],'accuracy':{k:v['acc'] for k,v in z['metrics'].items()},
        'timing':[{**{k:x[k] for k in ['batch_size','median_ms','p90_ms']},'INT8_speedup_vs_FP32':x['median_ms']['FP32']/x['median_ms']['native_INT8']} for x in z['timings']],
        'serialized_state_bytes':z['torch_state_file_bytes']})
for d in ['mnist','fashion']:
    for ar in ['plain','residual']:
        group=[x for x in cal if x['dataset']==d and x['arch']==ar]
        for ncal in [64,256,1024]:
            rows=[next(v for v in x['summary'] if v['n']==ncal and v['method']=='joint') for x in group]
            summary['calibration_sampling'].append({'dataset':d,'arch':ar,'calibration_n':ncal,
                'mean_distinct_configs_across5models_30draws_each':float(np.mean([x['distinct_configurations'] for x in rows])),
                'per_model_test_accuracy_p10_p90':[x['test_accuracy_p10_p90'] for x in rows]})
(OUT/'additional_experiment_results.json').write_text(json.dumps(summary,indent=2))
readme='''Additional experiments only — no report update in this batch.

1. native_execution.py: genuine CPU INT8 operators (FX/fbgemm) and physical
   channel pruning. Four seed-0 CNNs, official full test sets, batch1/64 timings.
   30 warmups,20repeats x10forwards,randomized order,2CPUthreads.
   INT8 is a separate baseline, not execution of the mixed2/4/8 search.
2. calibration_sensitivity.py:20trainedCNNs x3calibration sizes x30subsetdraws,
   joint/additive selection =3600decisions. Heldout2000 calibration pool;
   unchanged6bit storagecap. Draws overlap, so these are not independent models.
3. transformer_replication.py:pretrained facebook/opt-125m, WikiText2raw validation
   versus complete test.24MLPtensors,16coupledchannels,220equal-size mixedbit choices.
   Same4validation blocks for allselectors. Context/stride256;255targets/block;
   noBOS inserted. Reported PPL is specific to this protocol, not a literature
   score. OnlyMLPweights quantized; otherweights/activations remain floatingpoint.
   One checkpoint, not five independently trained transformerreplicates.
4. transformer_channel_control.py: same16channels and calibrationtargets;
   change only tensor-versus-output-channel quantization. Pruning zeroes producer
   bias; quantization leaves itFP inbothmodes. Operator difference is explicit.
5. transformer_weight_stats.py:descriptive ranges,roundingMSE andzero fractions.

Run CNN scripts with torch2.8.0+cu128,torchvision0.23.0+cu128,numpy2.2.5.
Run transformer scripts with torch2.6.0+cu124,transformers4.48.3,
numpy2.2.2,pyarrow26.0.1. CUDA4GB tested. No packages are installed globally.

Transformer public sources:
https://huggingface.co/facebook/opt-125m
revision27dcfa74d334bc871f3234de431e71c6eeba5dd6
https://huggingface.co/datasets/Salesforce/wikitext
revisionb08601e04326c79dfdd32d625aee71d232d685c3, wikitext-2-raw-v1
Pass --model-path and --data-path to transformer_replication.py. data-path points
to thefolder containing validation/test parquet files. Files must be downloaded
before running; script uses local-files-only. Checkpoint anddataset not bundled.
Pass --model-path to transformer_channel_control.py; --checkpoint (binfile) to
transformer_weight_stats.py. Tokenblocks and recorded paths permit exact checks.

Included20CNN checkpoints and prior budget JSONs are dependencies for the new
experiments, not newly trainedmodels. common.py downloads MNIST/FashionMNIST ifneeded.
Outputs are rawJSON/NPZ, actualnative state files, code.
Transformer cost audit is analyticalMLPpayload+FP32scales, excluding the same
unchangedFPweights; it is not a claim that a transformerpacket was serialized.
CNNnative file sizes are actualtorchstate files. Timing excludes loading/preprocess.
No ImageNet or modern multi-billion-parameter generalization claim is made.
'''
files=[]
for name in ['native_execution.py','calibration_sensitivity.py','transformer_replication.py','transformer_channel_control.py','transformer_weight_stats.py','common.py','budget.py','transformer_replication.json','transformer_channel_quantizer_control.json','transformer_weight_stats.json','transformer_cost_audit.json','transformer_token_blocks.npz','transformer_test_block_losses.npz']:
    files.append((R/name,name))
for pat in ['native_execution_*.json','calibration_sensitivity_*.json','calibration_loss_matrix_*.npz','budget_results_*.json']:
    files.extend((p,p.name) for p in sorted(R.glob(pat)))
for dirname in ['native_artifacts','checkpoints']:
    files.extend((p,str(p.relative_to(R)).replace('\\','/')) for p in sorted((R/dirname).glob('*')) if p.is_file())
manifest={name:{'bytes':p.stat().st_size} for p,name in files}
with zipfile.ZipFile(OUT/'additional_experiments.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p,name in files:z.write(p,name)
    z.writestr('README.txt',readme);z.writestr('manifest.json',json.dumps(manifest,indent=2));z.write(OUT/'additional_experiment_results.json','additional_experiment_results.json')
with zipfile.ZipFile(OUT/'additional_experiments.zip') as z:assert z.testzip() is None
print(json.dumps({'archive_bytes':(OUT/'additional_experiments.zip').stat().st_size,'cost_audit':cost,'channel_control':summary['transformer_same_channel_control']}))
