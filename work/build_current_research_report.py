"""Build portable thematic submission from completed measurements only."""
import json, re, sys, subprocess, shutil, time
from pathlib import Path
R=Path(__file__).resolve().parents[1];S=R/'submission';W=R/'work/report_revision'
SOURCES={'cifar.json':'outputs/resnet18_cifar10_p0_p1.json','opt.json':'work/plan_audit/transformer_checks.json','opt_items.json':'work/plan_audit/transformer_p0_items.json','opt_completion.json':'work/plan_audit/transformer_completion.json','opt_channels.json':'work/plan_audit/transformer_completion_correlations.json','small_cnn.json':'work/revision/summary.json','synthetic.json':'outputs/plan_audit_results.json','additional.json':'outputs/additional_experiment_results.json','theory.json':'work/plan_audit/theory_checks.json','compute_timing.json':'work/p0_p1/completion_actual_timing.json','completion_validation.json':'work/p0_p1/completion_validation.json'}
SOURCES['small_cnn_validation.json']='work/plan_audit/validation.json'
SOURCES.update({f'pilot_{i}.json':f'work/exp{i}_results.json' for i in [1,2,3]})
def clean(x):
 if isinstance(x,dict):return {clean(k):clean(v) for k,v in x.items()}
 if isinstance(x,list):return [clean(v) for v in x]
 if isinstance(x,str) and re.search(r'(?<![A-Za-z])[A-Za-z]:[/\\]',x):return '[external filesystem reference omitted for portability]'
 return x
def strip_links(s):
 s=re.sub(r'!\[[^\]]*\]\([^\n]*\)','',s)
 s=re.sub(r'\[([^\]]+)\]\([^\n]*?\)',r'\1',s)
 s=re.sub(r'(?<![A-Za-z])[A-Za-z]:[/\\][^\s)<>]*','[external path omitted]',s)
 return s
ABSTRACT='''Pruning and quantization share a perturbation-based objective but need not share an importance ordering. We analyze agreement through three factors: zeroing versus rounding, quantizer granularity under fixed support, and normalization under function-preserving rescaling. Five propositions separate exact identities from local and high-resolution approximations; exact counterexamples disprove universal ranking equivalence. Experiments include 4,800 synthetic settings, 20 small-CNN checkpoints, five CIFAR-adapted ResNet-18 models with 96 coordinates and channels each, and one OPT-125M checkpoint. Paired item and hierarchical model bootstrap intervals distinguish sampling uncertainty from training variability. Legal internal rescaling tests raw magnitude against independently recomputed curvature and percentile rankings. OPT matrix inference combines item bootstrap, permutation nulls, and a declared multiple-testing family. Equal-budget decisions include exploratory pruning-score mappings, five-bit OPT allocation, and reverse pruning at 30% and 50% sparsity. The evidence supports action-specific scoring: agreement depends on displacement, structural support, grid assignment, normalization, and the decision constraint rather than shared terminology.'''
REFS='''1. Yann LeCun, John S. Denker, and Sara A. Solla. Optimal Brain Damage. Advances in Neural Information Processing Systems 2, pp. 598–605, 1990 (conference 1989).
2. Babak Hassibi and David G. Stork. Second Order Derivatives for Network Pruning: Optimal Brain Surgeon. Advances in Neural Information Processing Systems 5, pp. 164–171, 1993 (conference 1992).
3. Markus Nagel, Rana Ali Amjad, Mart van Baalen, Christos Louizos, and Tijmen Blankevoort. Up or Down? Adaptive Rounding for Post-Training Quantization. Proceedings of ICML, PMLR 119, pp. 7197–7206, 2020.
4. Raghuraman Krishnamoorthi. Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper. arXiv:1806.08342, 2018.
5. Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep Residual Learning for Image Recognition. CVPR, pp. 770–778, 2016. DOI: 10.1109/CVPR.2016.90.
6. Susan Zhang et al. OPT: Open Pre-trained Transformer Language Models. arXiv:2205.01068, 2022.
7. Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer Sentinel Mixture Models. ICLR, 2017; arXiv:1609.07843. Introduces WikiText.
8. Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haffner. Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE 86(11), pp. 2278–2324, 1998. DOI: 10.1109/5.726791. MNIST reference.
9. Han Xiao, Kashif Rasul, and Roland Vollgraf. Fashion-MNIST: A Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747, 2017.
10. Alex Krizhevsky. Learning Multiple Layers of Features from Tiny Images. Technical Report, University of Toronto, 2009. CIFAR reference.
11. Mingjie Sun, Zhuang Liu, Anna Bair, and J. Zico Kolter. A Simple and Effective Pruning Approach for Large Language Models. ICLR, 2024; arXiv:2306.11695. Wanda.
12. Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. Proceedings of Machine Learning and Systems 6, 2024; arXiv:2306.00978.
13. Zhen Dong, Zhewei Yao, Daiyaan Arfeen, Amir Gholami, Michael W. Mahoney, and Kurt Keutzer. HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks. Advances in Neural Information Processing Systems 33, 2020; arXiv:1911.03852.
14. Elias Frantar, Sidak Pal Singh, and Dan Alistarh. Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning. NeurIPS 35, 2022; arXiv:2208.11580.
'''
PROOFS=r'''# Appendix A. Proofs and Extended Controls

## Proofs of P1–P5

**P1.** At a stationary diagonal quadratic, deleting coordinate $i$ costs $H_{ii}w_i^2/2$ and rounding it costs $H_{ii}e_i^2/2$. Their ratio is $e_i^2/w_i^2$ for nonzero $w_i$. Common positive multiplication preserves strict order and ties. The two-coordinate counterexample in Section 2 directly violates the requisite pairwise ordering with exact squared errors.

**P2.** If rounding maps the selected parameter to zero, the final parameter vector is identical to that produced by pruning on the same support. Applying any deterministic loss evaluation to identical parameter vectors and examples gives identical loss. The conclusion is independent of the Taylor approximation.

**P3.** Sufficiency follows by taking the trace of $H ee^T=cHww^T$. For necessity, assume equality against every positive-semidefinite $H$ and choose $H=vv^T$. Then $v^T(ee^T-cww^T)v=0$ for every $v$, forcing the symmetric matrix to vanish. Equal diagonal entries alone do not establish this identity.

**P4.** With zero conditional mean error, the linear expectation vanishes. The quadratic expectation is $\operatorname{tr}(H\mathbb E[ee^T])/2=s^2\operatorname{tr}(H)/24$. Substitute $s=\max|w|/K$, divide by diagonal pruning energy, and use the definition of the curvature-weighted crest factor. The log-correlation identity follows by expanding covariance and variance of $X$ and $X+2Z$. Deterministic RTN need not satisfy the assumed covariance.

**P5.** Apply the chain rule to $L'(\theta')=L(A^{-1}\theta')$. Contract the resulting gradient and Hessian with $A\delta$; the factors of $A$ cancel. Positive homogeneity of ReLU establishes the internal producer–consumer construction when producer bias is scaled as well. Quantization additionally requires $Q'(A\theta)=A Q(\theta)$ on the matched support.

**Compensated extension.** For positive-definite $H$, minimizing $\delta^TH\delta/2$ subject to $\delta_i=d$ yields $\delta=dH^{-1}e_i/(H^{-1})_{ii}$ by Lagrange multipliers. The minimum is $d^2/[2(H^{-1})_{ii}]$. Pruning and rounding still specify different $d$; compensation changes the optimization problem but does not erase action dependence.

### Detailed algebra and boundary conditions

For P1, write an exact stationary quadratic as $L(w+\delta)-L(w)=\sum_i H_{ii}\delta_i^2/2$. A one-coordinate deletion substitutes $\delta_i=-w_i$; rounding substitutes $\delta_i=e_i$. Hence $Q_i=(e_i^2/w_i^2)P_i$ whenever $w_i\ne0$. For positive $P_i>P_j$, strict order is preserved if and only if $r_i/r_j>P_j/P_i$ when $r_j>0$; the undivided condition $r_iP_i>r_jP_j$ also covers zero ratios. A positive common ratio preserves ties as well as strict comparisons. A zero common ratio collapses every quantization score to a tie and does not generally preserve the pruning ordering. If $w_i=0$, deletion has zero cost and its rounding action is evaluated directly. Substituting the P1 counterexample gives $e=(0,-0.1)$, completing the exact reversal without a remainder term.

For P2, let $S$ be the fixed support and assume $Q(w_i)=0$ for all $i\in S$. Both interventions set coordinates in $S$ to zero and leave every coordinate outside $S$ fixed. The resulting full parameter vectors are identical. Deterministic evaluation on identical examples therefore gives identical loss, even across ReLU boundaries or at a nonstationary point. The dead-zone inequality is a sufficient way to obtain this identity; tie conventions must be specified at exactly half a grid step.

For P3, define the symmetric matrix $M=ee^T-cww^T$. Equality of the two quadratic forms for every positive-semidefinite $H$ is equivalent to $\operatorname{tr}(HM)=0$ for every such $H$. Testing $H=vv^T$ gives $v^TMv=0$. Coordinate basis vectors first show that all diagonal entries vanish; vectors $v=e_i+e_j$ then show that all off-diagonal entries vanish. Thus $M=0$. Conversely, $M=0$ gives equality against every $H$ immediately. For $w\ne0$ and $c>0$, this means $e=\pm\sqrt c\,w$, a much stronger condition than equal coordinatewise energies. For a single fixed Hessian, other directions can give the same scalar cost; the necessity statement expressly quantifies over every positive-semidefinite Hessian.

For P4, condition on a fixed group, gradient and Hessian. With $\mathbb E[e]=0$ and $\mathbb E[ee^T]=s^2I/12$, the linear term has expectation zero and

$$\mathbb E[\tfrac12e^THe]=\tfrac12\operatorname{tr}(H\mathbb E[ee^T])=\frac{s^2}{24}\operatorname{tr}(H).$$

For diagonal nonnegative curvature with positive trace and positive pruning energy, substitution of $s=\max_i|w_i|/K$ gives

$$\frac{\mathbb E[Q_g]}{P_g}=\frac{\max_i|w_i|^2\sum_iH_{ii}}{12K^2\sum_iH_{ii}w_i^2}=\frac{\kappa_g^2}{12K^2}.$$

Zero trace or zero pruning energy must be handled directly, without dividing. The expectation is exact for the quadratic surrogate under the stated error law; using it for a nonlinear loss also needs control of the Taylor remainder. Deterministic maxabs RTN alone does not imply that error law. Finally, for $X=\log P_g$, $Z=\log\kappa_g$, and $Y=X+2Z+\text{constant}$, covariance expansion gives $\operatorname{Cov}(X,Y)=V_X+2C$ and $\operatorname{Var}(Y)=V_X+4V_Z+4C$. Dividing by the positive standard deviations proves the displayed correlation formula.

For P5, the linear change of coordinates has constant Jacobian $A^{-1}$. The chain rule therefore introduces no extra derivative-of-Jacobian term: $g'=A^{-T}g$ and $H'=A^{-T}HA^{-1}$. With $\delta'=A\delta$,

$$g'^T\delta'=g^T\delta,\qquad \delta'^TH'\delta'=\delta^TH\delta.$$

For the internal pair, $W_2\operatorname{ReLU}(W_1x+b_1)+b_2$ is unchanged by $(W_1,b_1,W_2)\mapsto(\alpha W_1,\alpha b_1,W_2/\alpha)$ because ReLU is positively homogeneous. Folding BatchNorm first makes the relevant affine bias explicit. Common positive multiplication within a layer also preserves its percentile ordering. These statements do not give invariance for arbitrary per-channel scaling under a shared tensor quantizer: the quantizer must separately satisfy $Q'(A\theta)=AQ(\theta)$.

For the compensated extension, use the Lagrangian $\mathcal L(\delta,\lambda)=\delta^TH\delta/2-\lambda(e_i^T\delta-d)$. Stationarity gives $H\delta=\lambda e_i$, and the constraint gives $\lambda=d/(H^{-1})_{ii}$. Substitution yields the stated minimum. For a multi-coordinate constraint $C\delta=d$ with independent rows, the corresponding solution is $\delta=H^{-1}C^T(CH^{-1}C^T)^{-1}d$, with cost $d^T(CH^{-1}C^T)^{-1}d/2$. This assumes positive-definite curvature and unconstrained compensation outside the selected support. Semidefinite curvature, damping, restricted compensation, or nonlinear recovery require their own feasibility and approximation arguments.

'''
def main():
 started=time.perf_counter()
 c=json.loads((R/SOURCES['cifar.json']).read_text());o=json.loads((R/SOURCES['opt_completion.json']).read_text())
 validation=json.loads((R/SOURCES['completion_validation.json']).read_text(encoding='utf-8-sig'))
 assert c['status']==o['status']=='complete' and len(c['runs'])==5 and validation['status']=='pass'
 (S/'evidence').mkdir(parents=True,exist_ok=True);provenance=[]
 for name,relative in SOURCES.items():
  src=R/relative;obj=json.loads(src.read_text(encoding='utf-8-sig'));dst=S/'evidence'/name;dst.write_text(json.dumps(clean(obj),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
  provenance.append({'source':relative,'packaged':'evidence/'+name,'transformation':'Only external filesystem reference strings are redacted; numerical values unchanged.'})
 body=(W/'main_text.md').read_text(encoding='utf-8-sig')
 body=body.replace('CIFAR-adapted ResNet-18, and OPT-125M','CIFAR-adapted ResNet-18 [5,10], and OPT-125M [6,7]')
 body=body.replace("Wanda's elementwise score", "Wanda's elementwise score [11]").replace('The AWQ-style score','The AWQ-style score [12]')
 title='---\ntitle: "When Do Pruning and Quantization Importance Criteria Agree?"\nsubtitle: "A three-factor audit of current measured evidence"\nlang: en\n---\n\n'
 old=(W/'report_before_thematic.md').read_text(encoding='utf-8-sig')
 ext=old[old.index('## 7. Additional'):old.index('## 8. Expanded')]+old[old.index('## Appendix A.'):old.index('## Appendix B.')]
 ext=re.sub(r'### A\.(\d+) ',r'### A.6.\1 ',ext)
 pilots=old[old.index('## Appendix B.'):old.index('## Appendix C.')]
 sys.path.insert(0,str(W));from completion_appendix import build
 appendix=PROOFS+build()+'\n## A.6 Extended small-CNN numerical controls\n\nThe following controls use [small-CNN evidence](evidence/small_cnn.json), [synthetic and budget evidence](evidence/synthetic.json), and [additional experiments](evidence/additional.json). Repeated analyses of the same fitted checkpoints are not independent model replications.\n\n'+strip_links(ext).replace('## 7. Additional','### Additional').replace('## Appendix A.','### Supporting controls:')+'\n# Appendix B. Synthetic Pilots\n\n'+strip_links(pilots).replace('## Appendix B.','## Pilot details:')+'\n# Appendix C. Reproducibility and Coverage\n\nThe main report uses five completed CIFAR seeds, with 96 scalar and 96 coupled-channel candidates per seed, and one OPT checkpoint. All accuracy gates and the read-only completion validator pass. The CIFAR architecture is a proxy because ImageNet is unavailable locally. New controls include P20 absolute/rank mappings and diagnostic validation scores, OPT five-bit allocation, and 30% sparsity quota transfer.\n\n| Evidence | Packaged file |\n|---|---|\n'
 for name in SOURCES:appendix+=f'| {name} | [{name}](evidence/{name}) |\n'
 appendix+='\nVector figure exports: '+', '.join(f'[Figure {i}](figures/{name}.pdf)' for i,name in enumerate(['fig1_bit_sweep','fig2_granularity_paired','fig3_normalization_rescaling','fig4_decision_regret'],1))+'.\n'
 appendix+='\n[Figure values and paired intervals](evidence/figure_data.json) accompany the plots. Figure 2 resamples twelve channels within each of eight CIFAR blocks, jointly across quantizer modes, B=3000. Figure 4 uses five paired CIFAR model differences or OPT circular text blocks of length eight, B=3000, shared across three fixed calibration draws. These post-processing analyses use saved measurements; they are not new model evaluations.\n\n[Source and portability manifest](evidence/provenance.json) maps original input paths to packaged evidence. Only external filesystem references are redacted from evidence; numeric results are unchanged.\n'
 text=title+'## Abstract {.unnumbered}\n\n'+ABSTRACT+'\n\n'+body+'\n\n# References\n\n'+REFS+'\n'+appendix
 assert '\ufffd' not in text and 'Not measured / No values imputed' not in text
 (S/'report.md').write_text(text,encoding='utf8')
 (S/'appendices.md').write_text(appendix,encoding='utf8');(S/'evidence/provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
 css='''body{max-width:180mm;margin:24px auto;font:11pt/1.32 Georgia,serif;color:#17212b}h1,h2,h3{font-family:Arial,sans-serif;color:#17364b}h1{font-size:17pt}h2{font-size:13pt}h3{font-size:11pt}header h1{font-size:23pt}table{border-collapse:collapse;width:100%;font:9pt/1.2 Arial,sans-serif;margin:12px 0}th,td{border-bottom:1px solid #cbd5df;padding:5px;text-align:left;vertical-align:top}img{width:100%;height:auto}figure{margin:10px 0;break-inside:avoid}figcaption{font:8.5pt/1.2 Arial,sans-serif;color:#405568}a{color:#0072b2}math{font-size:1em}#TOC{font:8.5pt/1.2 Arial,sans-serif;border:1px solid #ccd6df;padding:5px 12px}#TOC ul{columns:2;margin:5px 0;padding-left:16px}.subtitle{font-size:11pt}@media print{@page{size:A4;margin:13mm 15mm}body{max-width:none;margin:0;font-size:9.5pt;line-height:1.12}h1{break-before:page;font-size:16pt;margin-top:0}header h1{break-before:auto}h1#research-question-and-verdict,h1#hypotheses-protocols-and-statistical-rules,h1#limitations{break-before:auto}p{orphans:3;widows:3;margin:.65em 0;break-inside:avoid}table{font-size:8.3pt}th,td{padding:3px}tr{break-inside:avoid}figure img{max-height:62mm;object-fit:contain}#TOC a{text-decoration:none}}'''
 (S/'style.css').write_text(css)
 sys.path.insert(0,str(R/'work/report_tools'));import pypandoc
 pandoc=str(R/'work/report_tools/pypandoc/files/pandoc.exe')
 for name in ['report','appendices']:
  subprocess.run([pandoc,name+'.md','-o',name+'.html','--standalone','--toc','--toc-depth=1','--mathml','--css=style.css'],cwd=S,check=True)
 counts={'main_text_words':len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b",body)),'abstract_words':len(ABSTRACT.split()),'complete_P0_P1_submission':True,'missing':[],'report_build_seconds':time.perf_counter()-started,'phase1_wall_seconds':c['completion_timing']['phase1_wall_seconds'],'export':'Pandoc HTML with native MathML; no LaTeX available; PDF includes full references and appendices'}
 (S/'evidence/build_status.json').write_text(json.dumps(counts,indent=2));print(json.dumps(counts))
 # A compact report is also the current workspace Markdown entrypoint.
 (R/'outputs/pruning_quantization_research_report.md').write_text(text.replace('](figures/','](../submission/figures/').replace('](evidence/','](../submission/evidence/').replace('](appendices.html)','](../submission/appendices.html)'),encoding='utf8')
if __name__=='__main__':main()
