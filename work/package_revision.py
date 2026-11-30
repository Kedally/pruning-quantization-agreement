from pathlib import Path
import json, zipfile, html
ROOT=Path(__file__).parent.parent;R=ROOT/'work'/'revision';OUT=ROOT/'outputs'
S=json.loads((R/'summary.json').read_text());training=json.loads((R/'training_results.json').read_text())
assert len(training['runs'])==20
assert training['protocol']['seeds']==list(range(5))
assert len(list((R/'checkpoints').glob('*.pt')))==20
assert len(list(R.glob('decision_recovery_mnist*.json')))+len(list(R.glob('decision_recovery_fashion*.json')))==20
readme='''真实任务修订版：复现与证据说明
================================
20个真实训练模型：MNIST/FashionMNIST x 普通/残差CNN x 种子0--4。
所有结果真实运行生成，没有把未执行方案写成结果。

环境：Python3.10.20；numpy2.2.5；torch2.8.0+cu128；torchvision0.23.0+cu128。
GPU：RTX3050 Laptop 4GB。importance和recovery脚本要求CUDA；未验证纯CPU路径。
建议在独立虚拟环境安装依赖（不要改用户全局环境）：
    pip install numpy==2.2.5
    pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

空目录重跑：将本包顶层全部.py文件复制到一个新目录，依次执行：
    python train.py
    python run_analysis.py
    python decision_recovery.py
    python summarize.py
数据首次从公共MNIST镜像及Fashion-MNIST作者GitHub下载到data/。
本包不重复携带公共数据，请使用相应数据集的官方下载源。
直接在本包目录运行时，脚本会复用已有完成结果；这是断点续跑，不算重新计算。

数据：官方训练60000固定拆为54000train、2000val、2000cal、2000reserve。
官方test10000不参与训练、范围选择、位分配或掩码选择。
MNIST_split_indices.npz/FashionMNIST_split_indices.npz保存确切划分。
训练10epochs，Adam0.001，第7轮后lr0.0001，验证CE最佳检查点。
20个原始检查点在checkpoints/，训练曲线在training_results.json。
未宣称严格收敛。训练默认TF32；load_model中的压缩评估明确关闭TF32。

实验一 importance.py：
32个固定随机抽样权重、8个耦合隐藏通道、4整层权重候选。
额外将同32个标量按1/2/4/8合组，以控制参数范围。
cal256；复核test前512；16候选做真实方向Hessian检查。
results/importance_*.json包含分数、负损伤计数、近似残差、浮点检查。
results/importance_samples_*.npz保存单样本CE增量。
标量层归一化只使用每层抽样8个坐标；有符号损伤除以层平均绝对损伤。
真实通道与整层操作范围不同，不能将它们的相关差直接解释为纯粒度因果效应。

实验二 robustness.py：
权重4bit：逐张量max、逐通道max、逐通道99%幅值剪裁；
激活FP/8bit/4bit：cal512最大值或99.9%范围。所有输入非负，激活unsigned。
恢复：无恢复；逐层偏置补偿；200步FP微调后重量化；200步QAT。
后两者同起点、同batch顺序、同lr和固定尺度。偏置补偿非等计算量训练也不是OBS。
另用亮度x0.6测试source/shifted校准；不是任意跨数据集迁移证明。
robustness_*.json与robustness_samples_*.npz保存逐项、逐样本结果。

实验三 budget.py：
每模型完整枚举四层{2,4,8}位的81配置；两预算分别等效均匀4bit/6bit实际存储上限。
cal前512选配置，test10000只做最终评价。不声称测试集最优。
字节成本包括头、FP32尺度、偏置、逐层字节padding及packed权重。
budget_artifacts/*.pqc为真实位打包模型；PackedFormat.decode解码验证零输出差。
*.pt为真实删除conv2输出和conv3输入后的结构化权重。
等预算指相同上限，配置可有剩余字节；uniform4在6bit上限是低用量参考。
全部28个两通道删除掩码也按cal选择。候选空间之外无全局最优主张。
剪枝评分复用是明确的P_l*2^(-2b)启发式，不代表所有剪枝算法。
P/层均值与P/参数数是两个单独规则，不可混淆。

decision_recovery.py：
预算选择冻结后做100步mixed-bit QAT；固定结构化掩码做100步FT。
同类规则使用同一训练顺序和更新步数；跨剪枝/量化可行参数空间不同。
未对恢复后的81/28空间重新穷举，不声称恢复后最优。

统计：五训练种子按数据集/架构分层，mean +/- t(4,.975)*sd/sqrt5。
测试样本bootstrap只测给定模型的样本变异，不能替代种子或跨分布不确定性。
主要采用绝对CE、准确率百分点，不再依赖近零分母的损伤比。
保存所有设置，包括负结果；未依据测试集挑选有利超参数。
五种子扩展发生于压缩分析前；不是公共预注册。

范围：解决了仅合成/无训练/无激活与恢复/无联合与真实存储实验的缺口。
没有覆盖ImageNet、LLM、所有量化器或硬件；没有执行整数kernel速度测试。
这些是必须保留的适用范围，不应以删除limitations段落来冒充解决。

synthetic/保留原稿三个NumPy受控实验和原始结果，作为理论机制对照。
manifest.json记录本包源代码、检查点与结果的文件名及大小；排版源文件不影响实验复现。
'''
(R/'README.txt').write_text(readme,encoding='utf8')
(R/'requirements.txt').write_text('numpy==2.2.5\ntorch==2.8.0\ntorchvision==0.23.0\n',encoding='utf8')
files=[]
for p in R.rglob('*'):
    if not p.is_file():continue
    rel=p.relative_to(R)
    if any(v in ['data','__pycache__'] for v in rel.parts):continue
    if p.name.startswith('pre_') or p.suffix=='.log':continue
    if p.suffix in ['.py','.json','.npz','.pt','.pqc','.txt']:files.append((p,str(rel).replace('\\','/')))
for n in ['exp1.py','exp2.py','exp3.py','exp1_results.json','exp2_results.json','exp3_results.json']:
    files.append((ROOT/'work'/n,'synthetic/'+n))
manifest={name:{'bytes':p.stat().st_size} for p,name in files}
(R/'manifest.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(OUT/'revised_reproducibility.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p,name in files:z.write(p,name)
    z.write(R/'manifest.json','manifest.json')
with zipfile.ZipFile(OUT/'revised_reproducibility.zip') as z:assert z.testzip() is None

# A navigable evidence supplement: actual values, uncertainty and scope matrix.
parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>修订版证据附录</title><style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:15px/1.7 "Microsoft YaHei",sans-serif;color:#172b40}h1,h2{color:#145c81}table{border-collapse:collapse;width:100%;margin:16px 0;font-size:13px}td,th{padding:8px;border:1px solid #dbe2e8;text-align:left}th{background:#edf3f7}details{margin:20px 0;padding:12px;background:#f7f9fb}pre{white-space:pre-wrap;font-size:13px}a{color:#145c81}</style><h1>修订版：实验与证据附录</h1><p>正文保持8页。本附录记录全部设置及分层结果；不是用未执行方案替代数据。</p>']
parts.append('<h2>证据规模</h2><pre>'+html.escape(json.dumps(S['counts'],indent=2))+'</pre>')
parts.append('<h2>已补齐与未覆盖</h2><p>已补：真实有标签训练、两种架构、BN/残差/通道耦合、量化器与激活范围、恢复、协变量变化、完整有限空间穷举、实际位打包、物理结构化删除、种子和测试样本两类变异。未覆盖：ImageNet/LLM总体、大网络全局最优、恢复后穷举、整数执行速度和任意分布迁移。</p>')
for g in S['groups']:
    parts.append('<h2>'+g['dataset']+' / '+g['arch']+'</h2>')
    parts.append('<p>FP accuracy: %.3f ± %.3f%% (95%% t half-width, five seeds).</p>'%(g['baseline_acc']['mean'],g['baseline_acc']['ci95_half']))
    for section in ['importance','robustness','budget','decision_recovery','shift']:
        parts.append('<details><summary>'+section+'</summary><pre>'+html.escape(json.dumps(g[section],ensure_ascii=False,indent=2))+'</pre></details>')
parts.append('<h2>数值与存储核对</h2><pre>'+html.escape(json.dumps(S['evidence'],indent=2))+'</pre>')
parts.append('<h2>完整复现说明</h2><pre>'+html.escape(readme)+'</pre></html>')
(OUT/'revision_evidence.html').write_text('\n'.join(parts),encoding='utf8')
print(json.dumps({'packaged_files':len(files)+1,'zip_bytes':(OUT/'revised_reproducibility.zip').stat().st_size,'pages':8}))
