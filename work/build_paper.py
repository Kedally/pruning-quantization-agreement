from pathlib import Path
import json, html, re, shutil, zipfile
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('CNB','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('MATH','C:/Windows/Fonts/cambria.ttc',subfontIndex=1))
pdfmetrics.registerFontFamily('CN',normal='CN',bold='CNB',italic='CN',boldItalic='CNB')
INK=HexColor('#172B40'); BLUE=HexColor('#145C81'); LIGHT=HexColor('#EDF3F7'); GREY=HexColor('#566677')
styles={
 'body':ParagraphStyle('body',fontName='CN',fontSize=10.1,leading=16.8,textColor=INK,spaceAfter=8,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CN',fontSize=8.6,leading=13.5,textColor=GREY,spaceAfter=6,wordWrap='CJK'),
 'h1':ParagraphStyle('h1',fontName='CNB',fontSize=16,leading=23,textColor=BLUE,spaceAfter=13,wordWrap='CJK'),
 'h2':ParagraphStyle('h2',fontName='CNB',fontSize=11.2,leading=18,textColor=INK,spaceBefore=5,spaceAfter=6,wordWrap='CJK'),
 'title':ParagraphStyle('title',fontName='CNB',fontSize=24,leading=33,textColor=INK,spaceAfter=12,wordWrap='CJK'),
 'eq':ParagraphStyle('eq',fontName='CN',fontSize=10.1,leading=18,textColor=BLUE,leftIndent=12,spaceBefore=3,spaceAfter=9,wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='CN',fontSize=8.4,leading=12.5,textColor=INK,wordWrap='CJK'),
}
pages=[]
def page():
 p=[]; pages.append(p); return p
def add(p,t,kind='body'): p.append((kind,t.replace('S̃<sub>G</sub>','S<sub>G</sub><sup>norm</sup>')))
def table(p,heads,rows,widths=None): p.append(('table',{'heads':heads,'rows':rows,'widths':widths}))
def fmt(x,d=3): return f"{x['mean']:.{d}f} ± {x['ci95_half']:.{d}f}"

p=page()
add(p,'同一曲率，不同重要性：<br/>剪枝与量化何时一致，何时分歧？','title')
add(p,'Pruning and Quantization Importance: Perturbation, Granularity, and Normalization','small')
add(p,'Mini research paper  |  理论分析与三个可复现的受控实验  |  2026 年 11 月','small')
add(p,'摘要','h2')
add(p,'剪枝与量化都通过改变参数降低部署成本，但“参数重要性”并不是脱离操作而存在的固有属性。本文以压缩操作引起的损失增量为共同参照，分析置零与舍入、权重与分组、全局与层内归一化三个因素。我们证明：在驻点处，单权重的两种二阶损伤之比等于相对量化误差平方；分组后，误差方向与 Hessian 的非对角项决定该关系能否延续；层内归一化虽然可以消除部分参数化尺度，却也可能抹去真实的跨层代价差异。两个严格反例进一步表明，共享曲率甚至逐权重排序完全一致，都不足以保证通道排序一致。')
add(p,'三个实际运行的实验分别使用对角二次模型、相关分组二次模型和函数等价的两层 ReLU 网络。实验一中，同曲率条件下 4-bit 舍入与剪枝的 Spearman 相关系数为 0.001 ± 0.007；相对误差恒定的对照则为 1。本文的结论是：可以共享敏感度估计与优化形式，但只有在扰动统计、分组结构和排序单位匹配时，才有依据复用一个标量排序。所有实验均为机制验证，不是已训练视觉模型或大语言模型的压缩基准。')
add(p,'关键词：模型压缩；重要性迁移；二阶敏感度；舍入误差；尺度不变性','small')
add(p,'1  研究问题与贡献边界','h1')
add(p,'本文研究的问题不是“哪一种压缩算法最好”，而是：在同一个模型上，依据剪枝损伤保留的对象，是否也应获得更多量化精度？将重要性理解为操作条件下的损伤，有助于区分三个命题：两种分数形式相似、两种排序相关，以及把一种排序用于另一种决策仍然有效。三个命题互不等价；较高的整体相关性也可能掩盖低损伤候选集中的严重误选。')
add(p,'OBD 通过局部二次近似产生曲率加权的剪枝分数 [1]；OBS 进一步允许其他参数补偿 [2]。Taylor 剪枝估计的是删除导致的任务变化 [3]；HAWQ-V2 同时使用曲率统计与量化误差 [4]；AdaRound 则显式优化舍入方向 [5]。因此，“剪枝只看幅值、量化只看 Hessian”并不是准确的文献划分。')
add(p,'Optimal Brain Compression 已将剪枝与量化纳入统一的压缩框架 [7]。本文不声称首次统一两者；贡献是给出排序一致性的条件、破坏该条件的反例，以及能逐项检验这些条件的实验。比较对象始终是同一目标、同一模型、相同候选粒度和固定恢复策略下的损伤。')

p=page()
add(p,'2  统一损伤模型与扰动类型','h1')
add(p,'2.1  先定义操作，再定义重要性','h2')
add(p,'设参数为 θ，评价损失为 L，候选组为 G。本文默认其余参数固定、压缩后不微调。置零扰动为 δ<sub>P,G</sub> = −θ<sub>G</sub>；b-bit 量化扰动为 δ<sub>Q,G</sub> = Q<sub>b,s</sub>(θ<sub>G</sub>) − θ<sub>G</sub>，其中量化尺度 s 在评估候选时固定。真实重要性定义为 D<sub>a,G</sub> = L(θ + δ<sub>a,G</sub>) − L(θ)，高分表示应保留或增加精度。非驻点处 D 可以为负；绝对值、平方和带符号增量不是同一目标。')
add(p,'令 g = ∇L(θ)、H = ∇²L(θ)，扰动均值为 μ，协方差为 Σ。在光滑邻域内：')
add(p,'E[D] = g<sup>T</sup>μ + ½ tr[H(Σ + μμ<sup>T</sup>)] + E[R<sub>3</sub>]。　(1)','eq')
add(p,'若 Hessian 在扰动路径上为 M-Lipschitz，则 |R<sub>3</sub>| ≤ M‖δ‖³/6。置零可能是大扰动，因此二阶近似对剪枝未必比对高精度量化可靠。下文命题使用 g = 0、H ⪰ 0 和可忽略余项；实验一、二直接使用二次损失，使这些条件精确成立。')
add(p,'2.2  命题一：逐权重一致性由相对误差决定','h2')
add(p,'只改变第 i 个权重，记 h<sub>i</sub> = H<sub>ii</sub>、e<sub>i</sub> = Q(w<sub>i</sub>) − w<sub>i</sub>。即使完整 H 非对角，单坐标二阶损伤仍为：')
add(p,'P<sub>i</sub> = ½ h<sub>i</sub>w<sub>i</sub>²，　Q<sub>i</sub> = ½ h<sub>i</sub>e<sub>i</sub>² = r<sub>i</sub>P<sub>i</sub>，<br/>r<sub>i</sub> = e<sub>i</sub>² / w<sub>i</sub>²　(w<sub>i</sub> ≠ 0)。　(2)','eq')
add(p,'若所有 r<sub>i</sub> = c &gt; 0，则两种弱排序完全相同。这是充分条件，不是某个有限样本中排序一致的必要条件。精确的一致性要求每一对候选满足 sign(P<sub>i</sub> − P<sub>j</sub>) = sign(Q<sub>i</sub> − Q<sub>j</sub>)，包括并列关系。当 P、Q 均为正时，Q<sub>i</sub> &gt; Q<sub>j</sub> 当且仅当 P<sub>i</sub>/P<sub>j</sub> &gt; r<sub>j</sub>/r<sub>i</sub>。若 r∈[r<sub>min</sub>, r<sub>max</sub>] 且 r<sub>min</sub>&gt;0，P<sub>i</sub>/P<sub>j</sub>&gt;r<sub>max</sub>/r<sub>min</sub> 足以保证该对排序稳定；恰落在网格上的权重 r=0，不适用这个界。')
add(p,'反例一：取 H=I、w=(1, 0.49)，使用步长 1 的最近舍入网格 {−1,0,1}。剪枝损伤为 (0.5, 0.12005)，量化损伤为 (0, 0.12005)，排序严格反转。较大的权重已经精确可表示；较小的权重被舍入为零。反例无需曲率估计误差、跨层尺度或非线性。')
add(p,'2.3  可证伪假设 H1 与噪声模型','h2')
add(p,'H1：在同曲率、同粒度下，恒定相对误差保持剪枝排序；普通固定步长舍入不保证保持排序。前半部分可由违反式 (2) 的计算结果否定实现或前提；后半部分通过反例否定“恒等价”，并由实验测量实际偏离程度。若额外假设独立、零均值均匀误差 e∼U(−s/2,s/2)，则 E[Q<sub>i</sub>]=h<sub>i</sub>s²/24，排序只依赖曲率；若改为 e<sub>i</sub>=αw<sub>i</sub>u<sub>i</sub>、u∼U(−1,1)，则 E[Q<sub>i</sub>]=α²P<sub>i</sub>/3。两种假设不可互换；确定性舍入也不自动满足独立均匀噪声假设。')
add(p,'非驻点时，剪枝一阶项为 −g<sub>i</sub>w<sub>i</sub>，量化为 g<sub>i</sub>e<sub>i</sub>。常用 |g<sub>i</sub>w<sub>i</sub>| 是绝对变化代理，不等于带符号损伤；总体梯度为零也不意味着每个样本的绝对梯度为零。经验 Fisher、真实 Hessian 和输出重建曲率亦不能无条件互换。本文固定曲率与目标，正是为了先隔离操作差异。')

p=page()
add(p,'3  分组与归一化：一致性为何失效','h1')
add(p,'3.1  命题二：分组后必须匹配方向','h2')
add(p,'对任意候选组 G，二阶损伤为 P<sub>G</sub>=½w<sub>G</sub><sup>T</sup>H<sub>GG</sub>w<sub>G</sub>、Q<sub>G</sub>=½e<sub>G</sub><sup>T</sup>H<sub>GG</sub>e<sub>G</sub>。将逐权重分数相加会丢掉 Σ<sub>i&lt;j</sub> H<sub>ij</sub>δ<sub>i</sub>δ<sub>j</sub>。因此，通道的重要性不是其权重重要性的无条件可加总量。其差异取决于相关结构及误差符号，不能只靠通道大小解释。')
add(p,'令 M<sub>Q,G</sub>=E[e<sub>G</sub>e<sub>G</sub><sup>T</sup>]。对固定 c≥0，若要求对每一个半正定 H<sub>GG</sub> 都有 E[Q<sub>G</sub>]=cP<sub>G</sub>，则充要条件为：')
add(p,'M<sub>Q,G</sub> = c w<sub>G</sub>w<sub>G</sub><sup>T</sup>。　(3)','eq')
add(p,'证明：充分性由迹的线性性得到；必要性取 H=vv<sup>T</sup>，则 v<sup>T</sup>(M<sub>Q,G</sub>−cw<sub>G</sub>w<sub>G</sub><sup>T</sup>)v 对任意 v 为零，所以括号内矩阵为零。该命题讨论的是对所有曲率的分数比例关系，比一次实验中的同序更强。确定性扰动须满足 e<sub>G</sub>=±√c w<sub>G</sub>；仅有逐坐标误差平方成比例不够。要得到跨组同序，还需使用相同正比例 c。')
add(p,'反例二：两个组使用相同的 H=[[1,0.9],[0.9,1]]，其特征值为 0.1、1.9，故正定。取 w<sub>A</sub>=(10/11,10/9)，w<sub>B</sub>=(10/11,−10/9)，使用步长 1 的最近舍入。所有权重都满足 e<sub>i</sub>²=0.01w<sub>i</sub>²，逐权重弱排序完全相同，但：')
table(p,['候选组','剪枝损伤 P','量化损伤 Q','结论'],[['A','1.939598','0.001214','剪枝更重要'],['B','0.121416','0.019396','量化更重要']],[65,115,115,188])
add(p,'这里两种扰动在正相关方向和抵消方向上的投影不同。H2 是有条件的：非对角贡献较小、误差比例接近且分数间隔足够大时，排序有望稳定；否则不能保证一致。非对角项较小不是必要条件，例如 e=αw 仍可保持一致。“聚合必然提高一致性”是被上述例子否定的强假设。实验二检验随机实例中偏离的大小，不预设随粒度单调变化。')
add(p,'3.2  命题三：尺度不变性与代价校准不同','h2')
add(p,'层内归一化写为 S̃<sub>G</sub>=S<sub>G</sub>/a<sub>ℓ(G)</sub>，a<sub>ℓ</sub>&gt;0。它保持层内顺序，却可能改变跨层顺序。例如真实损伤 A 层=(100,200)、B 层=(1,2)，全局选择两项会选 B 的两项，总损伤 3；除以各层均值后，两层都变为 (2/3,4/3)，会选择各层第一项，总损伤 101。归一化在此改变了优化目标。')
add(p,'另一方面，f(x)=V ReLU(Ux) 满足 (U,V)→(cU,V/c)、c&gt;0 的函数等价性。原始幅值排序会变，平方幅值除以层均方幅值可消除这种全层尺度；若量化器也满足 Q(cW)=cQ(W)，真实置零与量化损伤应保持不变。H3：层内归一化能修复此类幅值尺度问题，但不能一般性地修复 P 与 Q 的不一致；对已校准的真实损伤再次归一化还可能损害跨层选择。')

e1=json.loads((ROOT/'work'/'exp1_results.json').read_text())
e2=json.loads((ROOT/'work'/'exp2_results.json').read_text())
e3=json.loads((ROOT/'work'/'exp3_results.json').read_text())
def s1(sigma,mode):return next(x for x in e1['summary'] if x['sigma_h']==sigma and x['mode']==mode)
def s2(r,m,regime='coherent'):return next(x for x in e2['summary'] if x['r']==r and x['group_size']==m and x['regime']==regime)
def s3(score,c=1.):return next(x for x in e3['summary'] if x['score']==score and x['c']==c)
def f2(x,d=3):return f"{x['mean']:.{d}f} ± {x['ci95_halfwidth']:.{d}f}"
def f3(x,d=3):return f"{x['mean']:.{d}f} ± {(x['ci95_high']-x['ci95_low'])/2:.{d}f}"

p=page()
add(p,'4  实验一：固定曲率，替换扰动','h1')
add(p,'共同评价协议','h2')
add(p,'所有实验先测每个候选单独干预的真实损伤，再比较分数。使用 Spearman ρ 衡量整体顺序；使用最低 k 项的重合率 O<sub>k</sub>=|A∩B|/k 衡量决策尾部；使用迁移成本比 R=Σ<sub>G∈A(S)</sub>D<sub>Q,G</sub>/Σ<sub>G∈A(DQ)</sub>D<sub>Q,G</sub> 衡量把代理 S 用于量化的代价。A 选择最低约 20%，R=1 是该单独损伤可加代理目标下的最优值。平均秩处理并列，选集并列按固定索引打破。')
add(p,'每个条件运行 30 个独立种子；不同条件复用同一随机实例以便配对比较。表中 ± 为 1.96×种子间样本标准差/√30。未将成千上万个权重当成独立重复。实验一中单坐标损伤可以精确相加；实验二、三通常不能，因此 R 不能直接称为联合压缩损失比。')
add(p,'设计与证伪标准','h2')
add(p,'构造 L(θ)=½Σ<sub>i</sub>h<sub>i</sub>(θ<sub>i</sub>−w<sub>i</sub>)²，n=2048，w<sub>i</sub>∼U(−1,1)，h<sub>i</sub>=exp(σz<sub>i</sub>)、z<sub>i</sub>∼N(0,1)，σ∈{0,1,3}。比较置零、恒定相对扰动 e=−0.1w，以及 b∈{2,3,4,8} 的对称最近舍入 Q<sub>b</sub>(w)=round(qw)/q，q=2<sup>b−1</sup>−1。范围固定为 [−1,1]，无剪裁。相对扰动是检验理论条件的对照，不称作实际 b-bit 量化器。')
add(p,'固定 σ 和同一权重后只替换扰动，排除粒度、归一化和曲率估计混杂。H1 的强竞争命题是“共享 Hessian 足以得到相同排序”。只要普通舍入出现可靠反向排序即否定它；若相对扰动对照出现偏离，则需检查式 (2) 的适用条件或实现。')
rows=[]
for sigma,mode,label in [(0,'relative_control','相对扰动，σ=0'),(0,'round_4','4-bit，σ=0'),(1,'round_4','4-bit，σ=1'),(3,'round_4','4-bit，σ=3')]:
 s=s1(sigma,mode); rows.append([label,fmt(s['rho']),fmt(s['overlap']),fmt(s['transfer_ratio'],2)])
table(p,['条件','ρ(P,Q)','低 20% 重合率','量化成本比 R'],rows,[129,118,118,118])
add(p,'表 1. 30 个种子的均值 ± 近似 95% 区间半宽。k=409；重合率不是 Jaccard。相对扰动在全部 σ 下均有 ρ=O=R=1。','small')
add(p,'结果解释','h2')
add(p,'同曲率时，普通 4-bit 舍入的相关系数接近零，选集重合率接近随机基线 k/n≈0.20。相反，恒定相对误差精确保持排序，说明失败来自误差模式而非二阶近似。曲率分布扩展到 σ=3 后，ρ 增至约 0.725：很敏感的坐标对两种扰动都更敏感，所以出现相关性。')
add(p,'但 ρ 较高并未保证低损伤候选选得准确，R 仍约 37.8。该比值的分母是专门挑选的、接近量化网格的低损伤权重，可能很小；不能解释为准确率下降 37.8 倍。完整结果还包含其他位宽：σ=0 时 2、3、8-bit 的 ρ 都接近零。此处支持的是“共享曲率可制造相关，却不足以保证决策迁移”，不是所有数据分布下相关性必定随 σ 单调增加。')

p=page()
add(p,'5  实验二：粒度与组内相互作用','h1')
add(p,'设计：对角线不变，只改变相关项','h2')
add(p,'使用 256 维二次回归 L(θ)=‖X(θ−w)‖²/(2n)，X=√n chol(H)<sup>T</sup>。参数分成 16 个互相独立的“层”，每层 16 个坐标，再分成 4 个各含 4 坐标的“通道”。这里名称仅表示嵌套分组，不声称模拟完整 CNN。比较 m=1、4、16 的候选组，候选数为 256、64、16；低 20% 取整后的 k 为 51、12、3。')
add(p,'每层构造下式，J<sub>d</sub> 表示 d×d 全一矩阵，D 的对角元素为 exp[N(0,0.5²)]，u<sub>ℓ</sub>∼U(0,1)，t<sub>ℓ</sub>=r u<sub>ℓ</sub>，r∈{0,0.5,0.9}：')
add(p,'H<sub>ℓ</sub> = D[(1−t<sub>ℓ</sub>)I + t<sub>ℓ</sub>{0.6 blockdiag(J<sub>4</sub>,J<sub>4</sub>,J<sub>4</sub>,J<sub>4</sub>) + 0.4J<sub>16</sub>}]D。　(5)','eq')
add(p,'该构造保证正定且 H 对角线不随 r 变化。权重幅值服从 U(0.05,1.75)；主条件权重同为正，对照随机分配正负号。量化步长固定为 0.25，网格为 [−1.75,1.75] 内 15 个对称点，无剪裁。评估完整 P、Q，以及只累加对角项的 P<sub>diag</sub>、Q<sub>diag</sub>。直接前向回归损失与二次式最大绝对偏差为 2.84×10<sup>−14</sup>。')
add(p,'证伪标准：若“粒度越粗，一致性越高”是普遍规律，则每个种子与相关强度下均须有 ρ<sub>1</sub>≤ρ<sub>4</sub>≤ρ<sub>16</sub>。若分组只是可加求和，则加入非对角项不应改变组级排序。二者都是比 H2 更强、可以直接否定的竞争解释。')
rows=[]
for r in [0,.5,.9]:rows.append([str(r)]+[f2(s2(r,m)['rho_P_Q']) for m in [1,4,16]])
table(p,['相关强度 r','Weight：m=1','Channel：m=4','Layer：m=16'],rows,[105,126,126,126])
add(p,'表 2. 同号权重下的 ρ(P,Q)，30 种子均值 ± 近似 95% 区间半宽。每一列内部的 r 对比使用相同权重、分组与曲率对角线。','small')
add(p,'结果与机制解释','h2')
add(p,'当 r=0 时，平均相关性随分组变粗而增加；当 r=0.9 时，趋势反转，而且 26/30 个种子违反上述单调增加条件。r 从 0 到 0.9 的配对变化，在通道级为 −0.129 ± 0.032，在层级为 −0.274 ± 0.103，而单权重级不变。由于每个尺度的候选数不同，跨尺度相关性的方差也不同；配对的 r 干预比只看三列均值更能定位相互作用。')
add(p,'随机符号对照在 r=0.9 下的 ρ 为 0.267、0.296、0.282，下降较弱。同号权重置零时，正相关方向上的损伤相互增强；舍入误差的符号混合会产生不同抵消。将 Q<sub>diag</sub> 与真实 Q 比较，通道和层级的 ρ 分别降为 0.837、0.740，按 Q<sub>diag</sub> 选择的单组损伤总和额外增加 37.7% ± 7.4% 与 27.8% ± 12.2%。这些结果支持式 (3) 的方向解释，但不宣称更粗粒度总是更差。')

p=page()
add(p,'6  实验三：归一化修复了什么？','h1')
add(p,'设计：函数不变，参数尺度变化','h2')
add(p,'生成 f(x)=V ReLU(Ux)，U∈R<sup>16×8</sup>、V∈R<sup>8×16</sup>，元素分别服从 N(0,1/8)、N(0,1/16)，共 256 个权重。目标为原始网络输出；L=½ E<sub>x</sub>‖f<sub>压缩</sub>(x)−f(x)‖²。每个种子用 256 个标准高斯输入校准，用独立 2048 个输入测试；共 30 个种子。网络未训练，目标是输出重建损伤而非分类准确率。')
add(p,'应用 c∈{0.1,1,10} 的等价变换 (U,V)→(cU,V/c)。每层使用对称 3-bit 量化，s=max|W|/3、整数点 −3,…,3，单候选评估期间冻结尺度。该量化器随层尺度同步变化，因此量化操作具有函数等价性。精确计算每个权重的置零 P 和舍入 Q，包括 ReLU 激活边界变化；比较幅值平方 M、M/层均值、P、Q、Q/层均值。选取 51 个最低分权重，并另测联合压缩后的测试损失。')
add(p,'H3 的检验包含两个独立问题：归一化能否恢复等价参数化下的同一选集，以及恢复后是否能预测量化损伤。若归一化后仍随 c 改变选集，第一项失败；若选集稳定但 R 明显大于 1，则“尺度修复足以带来指标等价”的竞争解释失败。')
rows=[]
for label,name in [('幅值平方 M','magnitude'),('M / 层均值','magnitude_layermean'),('真实剪枝 P','pruning_damage'),('真实量化 Q','quantization_damage'),('Q / 层均值','quantization_damage_layermean')]:
 s=s3(name);rows.append([label,f3(s['rho_Q']),f3(s['isolated_Q_cost_ratio'],2),f"{1000*s['test_joint_Q_loss']['mean']:.3f}"])
table(p,['排序依据 (c=1)','与 Q 的 ρ','单项量化成本比 R','联合测试损失 ×10³'],rows,[115,112,128,128])
add(p,'表 3. ρ、R 为 30 种子均值 ± 近似 95% 区间半宽；末列为独立测试集上的联合量化损失均值。Q 只对校准集上单项损伤之和最优，不是联合掩码的最优解。','small')
add(p,'结果：不变性不等于可迁移性','h2')
add(p,'真实 P、Q 在各个 c 下不变，最大损伤数值差为 3.89×10<sup>−16</sup>。原始幅值选集相对 c=1 的保留率，在 c=0.1、10 时只有 41.6%、60.2%；归一化幅值和真实损伤的选集保留率均为 100%。但归一化幅值用于量化时仍有 R=10.48，P 用于量化时 R=8.35；因此修复尺度不变性并没有修复扰动错配。')
add(p,'对真实 Q 再除以层均值，得到 R=1.029，近似 95% 区间为 [1.014,1.044]。归一化改变层间绝对损伤，代价较小但可测。另一方面，其联合测试损失相对全局 Q 的配对差仅为 3.13×10<sup>−5</sup> ± 4.52×10<sup>−5</sup>，区间包含零，不能据此声称联合压缩表现显著变差。这个差异也说明，有必要同时报告排序、单项成本和联合结果。')
add(p,'本实验只缩放整个层；更一般的逐通道等价变换，未必能由一个层均值消除。如果量化器改为固定绝对步长，缩放后 Q(cW)=cQ(W) 不再成立，真实量化损伤变化属于压缩操作变化，不能简单归为评分失真。')

p=page()
add(p,'7  讨论：可以统一什么？','h1')
add(p,'7.1  统一的是条件化损伤，而非无条件标量','h2')
add(p,'实验支持的统一对象是“模型敏感度 × 特定压缩动作造成的扰动”，而不是一个与动作无关的参数分数。给定候选组 G 和动作 a∈{保留、删除、量化到 b 位}，可以共用梯度与曲率估计，再为每个动作代入不同的均值、协方差或实际误差。组间相互作用可忽略时，可写出近似资源约束优化：')
add(p,'min<sub>{a<sub>G</sub>}</sub> Σ<sub>G</sub> C<sub>G</sub>(a<sub>G</sub>)，　s.t. Σ<sub>G</sub> B<sub>G</sub>(a<sub>G</sub>) ≤ B<sub>max</sub>，<br/>C<sub>G</sub>(a)=g<sub>G</sub><sup>T</sup>μ<sub>G,a</sub>+½tr(H<sub>GG</sub>M<sub>G,a</sub>)。　(4)','eq')
add(p,'B 应采用实际存储或执行成本，包含稀疏索引、尺度和硬件对齐开销。不同尺寸的组不能只按总损伤排序；损伤/节省成本可作局部启发式，但离散预算问题不保证由比值贪心求得最优。多位宽分配更应比较相邻位宽的损伤差 C<sub>G</sub>(b)−C<sub>G</sub>(b+1) 与额外成本，而不是把“剪枝重要性高”直接译为“固定增加几位”。最近舍入在网格不嵌套时，单个权重的误差也未必随位数单调下降。')
add(p,'HAWQ-V2 的实际候选度量结合平均 Hessian trace 与量化误差能量，其理论分析具有特定扰动方向等假设 [4]。本文的均匀噪声推导是另一组明确假设下的推论，并非将该论文的结论扩展到任意舍入。Group Fisher 使用资源减少量进行归一化 [6]，这也不同于为了让各层均值相等而归一化。')
add(p,'7.2  恢复策略是必须固定的额外条件','h2')
add(p,'OBS 不是简单的“完整 Hessian 版固定置零”。它允许其他权重调整：在 g=0、H 正定且只固定 δ<sub>i</sub>=d 的二次约束问题中，最小损伤为 d²/[2(H<sup>−1</sup>)<sub>ii</sub>] [2]。取 d=−w<sub>i</sub> 得到剪枝分数；取 d=e<sub>i</sub> 则得到相同补偿空间下的量化分数。曲率因子仍然可共享，扰动幅度仍然不同。若一侧允许微调、另一侧固定权重，就不能把所得差异归因于扰动类型。')
add(p,'8  Limitations','h1')
add(p,'第一，证据范围有限。实验一、二是精确二次机制模型；实验三是随机初始化、教师输出匹配的 ReLU 网络，没有训练、标签或真实任务准确率。它们可以否定普遍等价、检验不变性，却不能估计这些现象在 ImageNet 或 LLM 中发生的频率，也不能宣称某种算法实用上优于另一种。')
add(p,'第二，本研究主要考察权重量化、固定尺度和无微调压缩。激活异常值、剪裁偏差、per-channel 尺度、BatchNorm、残差耦合、量化感知训练和补偿更新会改变 μ、M 或有效曲率。实验二的“通道/层”是嵌套坐标组，不等同于真实卷积层的全部结构约束。')
add(p,'第三，低 20% 选择是等成本诊断，并非真实混合精度部署。单组损伤之和不含组间交互；实验三另测联合扰动，但没有穷举最优联合掩码。较大损伤比可能来自分母接近零，不能直接解释为同倍数的准确率下降。报告的区间仅描述随机实例间变异，不覆盖数据集迁移或超参数搜索的不确定性。')

p=page()
add(p,'9  结论与可复现性','h1')
add(p,'剪枝与量化的重要性何时一致，取决于三件事：扰动的相对幅度是否一致、分组后误差方向是否通过同一曲率几何传播，以及跨层排序是否仍使用可比较的损伤单位。参数量、幅值或 Hessian 本身都不足以决定答案。相同敏感度可以产生不同排序；不同排序仍可共享一个动作条件化的优化框架。')
add(p,'本文给出了两个严格反例，并实际执行三个实验。它们支持“有条件可迁移”这一主张，同时否定“同一曲率必然同序”“逐权重同序必然分组同序”“归一化总能修复差异”三个过强推断。对真实模型的下一步，应冻结模型、校准集、粒度和恢复策略，先比较单候选真实损伤，再检验预算相同的联合决策，而不是仅报告两串分数的相关系数。')
add(p,'复现说明','h2')
add(p,'随附复现包包含 exp1.py、exp2.py、exp3.py 及三个逐种子结果 JSON。实验仅依赖 Python 与 NumPy；在解压目录依次执行 python exp1.py、python exp2.py、python exp3.py 即可重新生成数值。所有表格来自本次执行文件，摘要中的数值按显示精度四舍五入。未使用外部训练数据；数据、参数和曲率均按代码中的固定随机种子生成。表格中的 ± 为按独立随机种子计算的近似 95% 均值区间半宽，不是逐权重抽样误差。')
add(p,'对未来真实网络实验的预先判据','h2')
add(p,'使用至少两个训练收敛的模型，在校准集选择候选，在独立测试集测量损失。分别扫位宽、候选粒度和归一化规则，保持其余设置不变。若控制相对误差后排序仍偏离，检查一阶项、非对角项和 Taylor 余项；若同一等价重参数化改变真实量化损伤，检查量化网格是否也等比例缩放。将这些诊断与一次压缩后的真实任务损失联合报告，才足以判断理论失配是否具有部署影响。此段是后续方案，未计入本文三个已执行实验。')
add(p,'参考文献','h2')
refs=[
('[1]','Y. Le Cun, J. S. Denker, S. A. Solla. Optimal Brain Damage. NIPS 1989 / Advances in NIPS 2.','https://papers.nips.cc/paper/1989/file/6c9882bbac1c7093bd25041881277658-Paper.pdf'),
('[2]','B. Hassibi, D. G. Stork. Second Order Derivatives for Network Pruning: Optimal Brain Surgeon. NIPS, 1992.','https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html'),
('[3]','P. Molchanov et al. Importance Estimation for Neural Network Pruning. CVPR, 2019.','https://openaccess.thecvf.com/content_CVPR_2019/papers/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.pdf'),
('[4]','Z. Dong et al. HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks. NeurIPS, 2020.','https://proceedings.neurips.cc/paper_files/paper/2020/hash/d77c703536718b95308130ff2e5cf9ee-Abstract.html'),
('[5]','M. Nagel et al. Up or Down? Adaptive Rounding for Post-Training Quantization. ICML, 2020.','https://proceedings.mlr.press/v119/nagel20a.html'),
('[6]','L. Liu et al. Group Fisher Pruning for Practical Network Compression. ICML, 2021.','https://proceedings.mlr.press/v139/liu21ab.html'),
('[7]','E. Frantar, D. Alistarh. Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning. NeurIPS, 2022.','https://proceedings.neurips.cc/paper_files/paper/2022/hash/1caf09c9f4e6b0150b06a07e77f2710c-Abstract.html')]
for n,t,u in refs: add(p,f'{n} <link href="{u}" color="#145C81">{html.escape(t)}</link>','small')

def render():
    def rich(t):
        for char in ['∇','∼','⪰']:
            t=t.replace(char,f'<font name="MATH">{char}</font>')
        return t
    target=OUT/'pruning_quantization_mini_paper.pdf'
    c=canvas.Canvas(str(target),pagesize=(595.276,841.89))
    c.setTitle('剪枝与量化重要性：扰动、粒度与归一化'); c.setAuthor('Mini Research Paper')
    layout=[]
    for pn,blocks in enumerate(pages,1):
        c.setFillColor(GREY); c.setFont('CN',8)
        c.drawString(56,808,'MODEL COMPRESSION  /  MECHANISM STUDY')
        c.setStrokeColor(HexColor('#D6E0E7')); c.line(56,797,539,797)
        y=779
        for kind,item in blocks:
            if kind=='table':
                rows=[[Paragraph(str(x),styles['cell']) for x in item['heads']]]+[[Paragraph(str(x),styles['cell']) for x in rr] for rr in item['rows']]
                f=Table(rows,colWidths=item['widths'] or [483/len(rows[0])]*len(rows[0]),hAlign='LEFT')
                f.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,BLUE),('LINEBELOW',(0,-1),(-1,-1),.5,HexColor('#CCD7DE')),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7)]))
                gap=12
            else:
                f=Paragraph(rich(item),styles[kind]);gap=styles[kind].spaceAfter
                y-=styles[kind].spaceBefore
            w,h=f.wrap(483,720)
            y-=h
            if y<58: raise RuntimeError(f'Page {pn} overflow y={y:.1f}, block={str(item)[:80]}')
            f.drawOn(c,56,y);y-=gap
        c.setFont('CN',8);c.setFillColor(GREY);c.drawString(56,34,globals().get('FOOTER','理论命题与受控实验；不代表真实任务压缩基准'))
        c.drawRightString(539,34,f'{pn} / {len(pages)}')
        layout.append({'page':pn,'bottom_y':round(y,1)})
        c.showPage()
    c.save()
    # Readable/editable source with identical content and explicit page sections.
    chunks=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>剪枝与量化重要性</title><style>body{background:#eef2f5;color:#172b40;font:15px/1.7 "Microsoft YaHei",sans-serif}section{background:white;width:182mm;min-height:260mm;padding:18mm;margin:20px auto;box-shadow:0 2px 10px #ccd}h1{font-size:25px;color:#145c81}h2{font-size:18px}h3{font-size:16px}p{margin:9px 0}.eq{color:#145c81;padding:8px 12px;background:#edf3f7}.small{font-size:13px;color:#566677}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #ccd;padding:8px;text-align:left}th{background:#edf3f7}a{color:#145c81}@media print{body{background:white}section{box-shadow:none;margin:0;break-after:page;width:auto;min-height:0;padding:0}@page{size:A4;margin:18mm}}</style>']
    for blocks in pages:
        chunks.append('<section>')
        for kind,item in blocks:
            if kind=='table':
                chunks.append('<table><tr>'+''.join('<th>'+str(v)+'</th>' for v in item['heads'])+'</tr>')
                chunks.extend('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in item['rows']);chunks.append('</table>')
            else:
                tag={'title':'h1','h1':'h2','h2':'h3'}.get(kind,'p')
                item=re.sub(r'<link href="([^"]+)" color="[^"]+">',r'<a href="\1">',item).replace('</link>','</a>')
                chunks.append(f'<{tag} class="{kind}">{item}</{tag}>')
        chunks.append('</section>')
    chunks.append('</html>')
    (OUT/'pruning_quantization_mini_paper.html').write_text('\n'.join(chunks),encoding='utf-8')
    (ROOT/'work'/'layout.json').write_text(json.dumps(layout,indent=2),encoding='utf-8')
    print(json.dumps(layout)); print(target)

if __name__=='__main__':render()
