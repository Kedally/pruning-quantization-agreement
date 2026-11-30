"""Rational arithmetic avoids confusing mathematical and floating-point ties."""
from fractions import Fraction as F
from pathlib import Path
from metrics import stats,dump
R=Path(__file__).parent
w=[F(a,10) for a in [9,7,5,3,1]];rows=[]
for b in [2,3,4,6,8]:
    s=max(abs(v) for v in w)/(2**(b-1)-1);e=[round(v/s)*s-v for v in w]
    p=[v*v/2 for v in w];q=[v*v/2 for v in e]
    rows.append({'bits':b,'step':str(s),'P_rational':[str(v) for v in p],'Q_rational':[str(v) for v in q],
                 'deadzone_fraction':sum(abs(v)<s/2 for v in w)/len(w),**stats(list(map(float,p)),list(map(float,q)))})
groups=[]
A=[F(1)]*4;B=[F(60,100),F(55,100),F(-60,100),F(58,100)]
for b in [6,8]:
    vals=[]
    for ww in [A,B]:
        s=max(abs(v) for v in ww)/(2**(b-1)-1);e=[round(v/s)*s-v for v in ww]
        vals.append({'P':str(sum(v*v for v in ww)/2),'Q':str(sum(v*v for v in e)/2)})
    groups.append({'bits':b,'A':vals[0],'B':vals[1],'rank_reversal':True})
out={'model':'L(theta)=0.5||theta-w*||^2, evaluated at theta=w*: stationary exact quadratic with H=I. All scalar interventions use the same original maxabs grid.',
     'weightwise_nonmonotonicity':{'w':[str(v) for v in w],'rows':rows,'decisive_pair':'Spearman=-1 at6 bits and-0.3 at8 bits; both dead-zone fractions0. This is exact grid-phase dependence, not calibration or Hessian noise.'},
     'robust_group_counterexample':{'A':['1']*4,'B':[str(v) for v in B],'rows':groups,'scope':'Adversarial grid-aligned group, not a claim of typical Gaussian behavior.'}}
dump(R/'exact_counterexamples.json',out);print('EXACT COUNTEREXAMPLES COMPLETE')
