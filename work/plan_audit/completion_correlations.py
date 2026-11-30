"""Paired OPT 132-channel shifts and explicit matrix BH discoveries from saved data."""
from pathlib import Path
import sys,json
import numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent))
from audit_inference import bootstrap_indices,sampled_metrics,metrics_batch

def main():
 source=json.loads((R/'transformer_checks.json').read_text())['per_output_channel_extension'];items=json.loads((R/'transformer_p0_items.json').read_text());folder=R/'transformer_item_inference';labels=[r['layer'] for r in source['channels']];rows=[]
 methods=['magnitude','reconstruction_OBD','HAWQ_loss_trace','P20_actual','Wanda','AWQ_style','P_weights_actual']
 for j,method in enumerate(methods):
  z=[dict(np.load(folder/f'coupled_channel_{q}_{method}.npz')) for q in ['tensor','channel']]
  ix=bootstrap_indices(labels,3000,np.random.default_rng(120701+j))
  vals=[sampled_metrics(v['scores'],v['sensitivities'],ix).mean(0) for v in z];delta=vals[1]-vals[0]
  point=[metrics_batch(v['scores'],v['sensitivities']).mean(0) for v in z]
  rows.append({'method':method,'n':132,'blocks':12,'B':3000,'tensor_tau_b':float(point[0][0]),'channel_tau_b':float(point[1][0]),'paired_tau_shift':float(point[1][0]-point[0][0]),'tensor_ci95':np.quantile(vals[0][:,0],[.025,.975]).tolist(),'channel_ci95':np.quantile(vals[1][:,0],[.025,.975]).tolist(),'paired_shift_ci95':np.quantile(delta[:,0],[.025,.975]).tolist()})
 out={'status':'complete','paired_granularity':rows,'BH_discoveries':[r for r in items['rows'] if r.get('BH_reject_0_05')],'all_flags_discoveries':[r for r in items['rows'] if r.get('all_evidence_flags_pass')],'protocol':'Shared replacement resamples of 11 items within each of 12 blocks, paired across quantizers and the three fixed calibration draws. Mean of draw-specific rank statistics; no independent-checkpoint interpretation.'}
 (R/'transformer_completion_correlations.json').write_text(json.dumps(out,indent=2));print(json.dumps({'rows':len(rows),'BH':[(r['method'],r['quantizer']) for r in out['BH_discoveries']],'all_flags':[(r['method'],r['quantizer']) for r in out['all_flags_discoveries']]}))
if __name__=='__main__':main()
