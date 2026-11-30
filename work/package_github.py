"""Publish a curated local copy; no network, experiments or PDF rendering."""
import gzip, json, re, shutil
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'github_upload'
def main():
 D.mkdir(exist_ok=True)
 for sub in ['figures','evidence','work']: (D/sub).mkdir(exist_ok=True)
 for p in (R/'submission/figures').iterdir():
  if p.is_file():shutil.copy2(p,D/'figures'/p.name)
 compressed='cifar.json'
 for p in (R/'submission/evidence').glob('*.json'):
  if p.name==compressed:
   with (D/'evidence'/('cifar.json.gz')).open('wb') as raw:
    with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as z:z.write(p.read_bytes())
  else:shutil.copy2(p,D/'evidence'/p.name)
 for name in ['report.md','appendices.md']:
  text=(R/'submission'/name).read_text(encoding='utf8').replace('](evidence/cifar.json)','](evidence/cifar.json.gz)')
  (D/name).write_text(text,encoding='utf8')
 # Preserve source locations for imports. Cache and runtime directories are excluded.
 sources=list((R/'work').glob('*.py'))
 for folder in ['resnet18_cifar10','plan_audit','revision','report_revision']:
  sources.extend((R/'work'/folder).glob('*.py'))
 for p in sources:
  dest=D/p.relative_to(R);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
 for name in ['main_before_completion.md','main_text.md','report_before_thematic.md']:
  shutil.copy2(R/'work/report_revision'/name,D/'work/report_revision'/name)
 (D/'.gitignore').write_text('__pycache__/\n*.pyc\n.venv/\n*.pt\n*.pth\n*.npy\n*.npz\n*.log\n.DS_Store\nThumbs.db\n',encoding='utf8')
 readme='''# When Do Pruning and Quantization Importance Criteria Agree?

Read [the current report](report.md), including references and appendices, or [the separate appendices](appendices.md).

## Contents

- `report.md`: revised English report; no new experiments or PDF export in this revision.
- `figures/`: the four cited figures, each in 300 DPI PNG and vector PDF.
- `evidence/`: measured results, confidence intervals, validation records and provenance.
- `work/`: research and report-generation source code, retaining its import layout.

Five CIFAR-adapted ResNet-18 seeds each pass the >92% FP accuracy gate and contain 96 scalar coordinates and 96 coupled channels. CIFAR is an architectural proxy because ImageNet was unavailable locally. OPT controls include five-bit allocation and 30% reverse pruning. Experimental values are unchanged by the wording revision.

## Evidence and reproducibility

`evidence/cifar.json.gz` is a losslessly compressed copy of the complete CIFAR JSON, including per-image measurements. All other evidence files remain JSON. Read the compressed file with Python:

```python
import gzip, json
with gzip.open("evidence/cifar.json.gz", "rt", encoding="utf-8") as f:
    results = json.load(f)
```

`evidence/provenance.json` records original experiment inputs and their packaged paths. Original filesystem references in evidence were redacted for portability without changing numerical values.

The source code is supplied for method inspection and reproduction. Full experiment reruns require the datasets, model checkpoints and per-item caches described in the code; they are not included here. Some launch/render scripts retain paths from the original Windows environment and require local configuration. Running the raw validators or report builders also requires their original `outputs/` and cache inputs; this curated folder is not a self-contained training environment. Report and figure generation use NumPy and Matplotlib; model evaluation additionally uses PyTorch, torchvision, transformers and PyArrow.

Cache filenames encode intervention tags directly. Expanded CIFAR runs use `p0p1_v3` and do not import caches from previous runs. When changing the model, data split or measurement protocol, start with a fresh run/cache directory. Saved evidence retains its original sample identifiers; numerical results and figures are unchanged by the code cleanup.

The local completion run took 10,973.07 seconds (3 h 2 min 53 s), counting overlapping workers once and excluding previously completed runs. Existing PDF/HTML report exports are deliberately omitted because they predate the latest Markdown wording changes.

## Publication

Use this directory as the repository root. No repository has been created remotely and no files have been pushed. No license is assigned here; redistribution rights should be selected by the project author.
'''
 (D/'README.md').write_text(readme,encoding='utf8')
 files=sorted(p for p in D.rglob('*') if p.is_file())
 print(json.dumps({'files':len(files),'bytes':sum(p.stat().st_size for p in files),'largest_file_bytes':max(p.stat().st_size for p in files),'source_files':len(sources)}))
if __name__=='__main__':main()
