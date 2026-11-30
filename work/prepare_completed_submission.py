"""Wait for real measurements, validate, build, and render for final visual review."""
import json,sys,time,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1]
NODE=Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/node/bin/node.exe')

def main():
 while True:
  c=json.loads((R/'outputs/resnet18_cifar10_p0_p1.json').read_text(encoding='utf8'))
  if c['status']=='complete':break
  if c['status']=='completion_interrupted':raise RuntimeError(c.get('error','Completion interrupted'))
  time.sleep(30)
 started=time.perf_counter()
 def call(args):
  result=subprocess.run(args,cwd=R,check=True,capture_output=True,text=True,encoding='utf8')
  print(result.stdout,flush=True)
  if result.stderr:print(result.stderr,flush=True)
  return result.stdout
 for file,out in [('work/validate_completion.py','work/p0_p1/completion_validation.json'),('work/plan_audit/validate_transformer_items.py','work/p0_p1/OPT_item_revalidation.json')]:
  raw=call([sys.executable,file]);obj=json.loads(raw);assert obj['status']=='pass'
  (R/out).write_text(json.dumps(obj,indent=2),encoding='utf8')
 for file in ['work/report_revision/complete_main_text.py','work/plot_final_figures.py','work/build_current_research_report.py']:
  call([sys.executable,file])
 call([str(NODE),'work/report_revision/render.cjs'])
 sys.path.insert(0,str(R/'work/report_tools'));import pymupdf as fitz
 folder=R/'work/report_revision/completed_pages';folder.mkdir(exist_ok=True)
 with fitz.open(R/'submission/report.pdf') as d:
  pages=[]
  for i,p in enumerate(d):
   p.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(folder/f'page_{i+1:02}.png')
   pages.append({'page':i+1,'first_lines':p.get_text().splitlines()[:3],'words':len(p.get_text().split())})
 elapsed=time.perf_counter()-started
 (R/'work/report_revision/completion_build_timing.json').write_text(json.dumps({'validation_build_render_seconds':elapsed,'pages':pages,'visual_review_required':True},indent=2),encoding='utf8')
 print(json.dumps({'stage':'completed report ready for visual review','pages':len(pages),'seconds':elapsed}),flush=True)

if __name__=='__main__':main()
