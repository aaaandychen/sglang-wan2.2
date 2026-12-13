import os
from pathlib import Path

tools = Path(__file__).resolve().parents[2] / ".local" / "vbench"
data = os.environ.get("WAN_VBENCH_ROOT")
if not data:
    root = os.environ.get("WAN_DATA_ROOT") or (tools.parent / "data-root").read_text().strip()
    data = Path(root) / "experiments/wan22-vbench"
data = Path(data)
os.chdir(data / "source")

from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import json,subprocess
rows=json.load(open('vbench2_i2v_full_info.json'))
def get(j):
 name=rows[j]['image_name']
 out=Path('candidates/%d.jpg'%j)
 if out.with_suffix('.url').exists():return
 for meta,folder in [('dc','crop/16-9/'),('full','images/')]:
  d=json.load(open(meta+'.json'))
  path=folder+name
  if not any(x['rfilename']==path for x in d['siblings']):continue
  repo=d['id']
  url='https://hf-mirror.com/datasets/'+repo+'/resolve/'+d['sha']+'/'+quote(path)
  ret=subprocess.run(['curl','--retry','1','--retry-delay','1','-C','-','--max-time','90','--connect-timeout','18','-fsSL',url,'-o',str(out)])
  if ret.returncode==0 and out.read_bytes()[:2]==b'\xff\xd8':
   out.with_suffix('.url').write_text(url.replace('hf-mirror.com','huggingface.co'))
   print(j,meta,out.stat().st_size,flush=True)
   return
 print(j,'failed')
with ThreadPoolExecutor(4) as ex:list(ex.map(get,[736,752,984,985,1036,1024,906,905,907,609,201,224,256,1057,96,910]))
