from pathlib import Path
import json, zipfile, sys
import numpy as np
from pypdf import PdfReader

root=Path(__file__).resolve().parent.parent
work=root/'work'; out=root/'outputs'
e3=json.loads((work/'exp3_results.json').read_text())
diff=[]
for seed in e3['design']['seeds']:
    rows={x['score']:x for x in e3['rows'] if x['seed']==seed and x['c']==1}
    diff.append(rows['quantization_damage_layermean']['test_joint_Q_loss']-rows['quantization_damage']['test_joint_Q_loss'])
paired={'mean':float(np.mean(diff)),'ci95_half':float(1.96*np.std(diff,ddof=1)/np.sqrt(len(diff)))}
r=PdfReader(str(out/'pruning_quantization_mini_paper.pdf'))
links=len({str(a.get_object()['/A']['/URI']) for p in r.pages for a in p.get('/Annots',[]) if '/A' in a.get_object()})
readme='''剪枝与量化重要性：三个受控机制实验
==================================================
本包包含论文中的实际执行代码与原始逐种子结果；无虚构数据。
实验属于合成机制研究，未训练真实数据集模型，不代表 ImageNet/LLM 压缩性能。

运行环境：Python 3.12.14，NumPy 2.3.5，CPU，float64。
实验运行只依赖 NumPy；不需要 PyTorch、外部数据集或网络。

安装和复现（在解压目录运行）：
    python -m pip install -r requirements.txt
    python exp1.py
    python exp2.py
    python exp3.py

每个程序将重写其同名 *_results.json；也会在终端打印简要汇总。
数值应在浮点误差范围内复现，实际字体排版不影响实验。

文件与种子：
1. exp1.py / exp1_results.json
   2048 个坐标的对角二次损失，种子 0--29。
   改变扰动类型及 log-curvature 标准差；2/3/4/8-bit 网格无剪裁。
   relative_control 是相对误差对照，不是真正的低比特量化器。
2. exp2.py / exp2_results.json
   256 维相关分组二次回归，随机发生器种子 12000--12029。
   粒度1/4/16，相关强度0/.5/.9，同号及随机符号对照。
   包含逐坐标完美同序、分组后反序的严格数值反例。
3. exp3.py / exp3_results.json
   随机教师匹配8→16→8 ReLU网络，种子3000--3029，无训练。
   校准输入256，独立测试输入2048；精确单权重损伤和联合掩码测试。
   等价层缩放c=.1/1/10，3-bit对称maxabs量化。

统计与指标：
- 所有 ± 区间为均值 ± 1.96*种子间样本标准差/sqrt(30)。
- Spearman使用并列平均秩；选择并列使用稳定索引顺序。
- 最低约20%选集的重合率是intersection/k，不是Jaccard。
- exp1 transfer_ratio与exp3 isolated_Q_cost_ratio是总单项成本比。
- exp2 *_regret定义为成本比减1，勿与前两者直接混用。
- exp2/exp3单项损伤之和通常不是同时压缩网络的真实损伤。
- exp3的真实Q排序仅对校准集可加代理目标最优；它不是最优联合掩码。
- 此处最低20%逐权重量化是等成本诊断，不是部署可执行的混合精度系统。

数值证据边界：
exp3 对真实Q除以层均值后的单项成本比显著高于1；
但其联合测试损失相对全局Q的配对差约3.13e-5 ±4.52e-5，包含0。
不能把后一结果写成“联合压缩表现显著变差”。

额外文件：
paired_check.json：上述联合测试差的配对核对值。
manifest.json：环境及代码/结果文件列表。
论文PDF和HTML正文由主交付链接另行提供。
'''
(work/'README_reproducibility.txt').write_text(readme,encoding='utf-8')
(work/'requirements.txt').write_text('numpy==2.3.5\n',encoding='utf-8')
(work/'paired_check.json').write_text(json.dumps(paired,indent=2),encoding='utf-8')
names=['exp1.py','exp2.py','exp3.py','exp1_results.json','exp2_results.json','exp3_results.json','README_reproducibility.txt','requirements.txt','paired_check.json']
manifest={'python':sys.version,'numpy':np.__version__,'files':names}
(work/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
with zipfile.ZipFile(out/'reproducibility_package.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in names+['manifest.json']:z.write(work/name,name)
with zipfile.ZipFile(out/'reproducibility_package.zip') as z:assert z.testzip() is None
print(json.dumps({'pages':len(r.pages),'reference_links':links,'paired_check':paired,'deliverables':[(p.name,p.stat().st_size) for p in out.iterdir()]}))
