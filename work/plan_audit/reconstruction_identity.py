"""Wanda identity on real activations versus actual loss Hessian; CPU only."""
from pathlib import Path
import sys,json
R=Path(__file__).parent;sys.path.insert(0,str(R.parent/'revision'))
import numpy as np
import torch
import torch.nn.functional as F
from common import get_data,load_model
from metrics import stats,dump
rows=[]
for p in sorted(R.glob('fixed_*.json')):
    d=json.loads(p.read_text());m=load_model(d['dataset'],d['arch'],d['seed']).cpu().double();x=get_data(d['dataset'])['cal'][0][:256].double();seen=[]
    h=m.conv2.register_forward_pre_hook(lambda mod,args:seen.append(args[0].detach()))
    with torch.no_grad():m(x)
    h.remove();X=F.unfold(seen[0],3,padding=1).transpose(1,2).reshape(-1,72);hdiag=X.square().mean(0).numpy()
    rs=[r for r in d['rows'] if r['layer']=='conv2'];w=np.array([r['w'] for r in rs]);jj=np.array([int(r['id'].split(':')[1])%72 for r in rs]);wanda=abs(w)*np.sqrt(hdiag[jj]);prec=.5*hdiag[jj]*w*w;ploss=.5*np.array([r['Hii'] for r in rs])*w*w
    rows.append({'dataset':d['dataset'],'arch':d['arch'],'seed':d['seed'],'n':len(rs),'Wanda_vs_reconstruction_OBD':stats(wanda,prec),'Wanda_vs_loss_OBD':stats(wanda,ploss),
                 'Wanda_squared_identity_max_error':float(np.max(abs(wanda*wanda-2*prec))),'negative_loss_Hii':sum(r['Hii']<0 for r in rs)})
# Same second moment, different first absolute moment: the complete activation
# distribution is not determined by H=E[x^2].
out={'real_CNN_rows':rows,'activation_stat_counterexample':{'distribution_A':'P(x=-1)=P(x=1)=0.5','distribution_B':'P(x=0)=0.99; P(x=-10)=P(x=10)=0.005',
    'E_x_squared':[1.,1.],'E_abs_x':[1.,.1],'conclusion':'A mean-absolute-activation saliency is not determined by reconstruction Hessian second moments alone.'},
    'normal_marginals_counterexample':{'construction':'X standard normal; independently choose S=+1 with probability0.8, otherwise-1; Y=S*X. Both marginals normal; joint copula is not Gaussian.',
        'Pearson':.6,'Spearman':.6,'incorrect_arcsine_conversion':float(6/np.pi*np.arcsin(.6/2))},
    'outlier_externality':[]}
for a in [1.,10.]:
    w=np.array([.2,.4,.6,.8,a]);s=np.max(abs(w))/7;e=np.round(w/s)*s-w
    out['outlier_externality'].append({'max_weight':a,'P_outlier':.5*a*a,'Q_outlier':.5*e[-1]**2,'Q_other_weights':float(.5*np.sum(e[:-1]**2)),'scale':s})
dump(R/'reconstruction_identity.json',out);print('IDENTITY COMPLETE',len(rows))
