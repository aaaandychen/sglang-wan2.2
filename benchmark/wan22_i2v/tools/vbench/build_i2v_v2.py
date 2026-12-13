import os
from pathlib import Path

tools = Path(__file__).resolve().parents[2] / ".local" / "vbench"
data = os.environ.get("WAN_VBENCH_ROOT")
if not data:
    root = os.environ.get("WAN_DATA_ROOT") or (tools.parent / "data-root").read_text().strip()
    data = Path(root) / "experiments/wan22-vbench"
data = Path(data)
os.chdir(data / "source")

from urllib.parse import unquote
from zipfile import ZipFile, ZIP_STORED
from hashlib import sha256
import json,html,struct,subprocess,sys
def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
dest=Path('../wan22-i2v-10-v2')
(dest/'images').mkdir(parents=True,exist_ok=True)
ff=next((tools / 'bin/imageio_ffmpeg/binaries').glob('ffmpeg-linux*'))
groups=['近静态','人脸表情','中等运动','大运动与运镜','多主体与细纹理']
meta=Path('vbench2_i2v_full_info.json')
data=read(meta)
ref={r['path'].split('/')[-1]:r['lfs']['oid'] for r in read('dctree.json') if r.get('lfs')}
old=[json.loads(l) for l in Path('../wan22-5x2-v1/cases.jsonl').read_text().splitlines()]
ids=list(map(int,sys.argv[1:]))
assert len(ids)==10 and len({data[j]['image_name'] for j in ids})==10
rows=[]
for i,j in enumerate(ids):
 r=data[j]
 key=f'i2v-{i+1:02}'
 name=r['image_name']
 urlfile=next(u for u in sorted(Path('candidates').glob('*.url')) if unquote(u.read_text()).split('/')[-1]==name)
 f=urlfile.with_suffix('.jpg')
 original=digest(f)
 assert original==ref[name], (name,original,ref[name])
 assert all(x['source'].get('original_sha256')!=original and x['prompt']!=r['prompt_en'] for x in old)
 img=dest/'images'/(key+'.png')
 subprocess.run([str(ff),'-nostdin','-loglevel','error','-xerror','-threads','4','-y','-i',str(f),'-vf','scale=1280:720:flags=lanczos,setsar=1','-frames:v','1','-pix_fmt','rgb24',str(img)],check=True)
 assert struct.unpack('>IIBB',img.read_bytes()[16:26])==(1280,720,8,2)
 src=dict(url='https://github.com/Vchitect/VBench/blob/master/vbench2_beta_i2v/'+meta.name,metadata_sha256=digest(meta),index_zero_based=j,dimension=r['dimension'],image_name=name,image_url=urlfile.read_text(),original_sha256=original)
 row=dict(id=key,task='i2v',category=groups[i//2],prompt=r['prompt_en'],seed=42,width=1280,height=720,num_frames=81,fps=16,image_path=img.relative_to(dest).as_posix(),image_sha256=digest(img),source=src)
 rows.append(row)
 print(key,j,name,flush=True)
assert len(set(x['image_sha256'] for x in rows))==10
(dest/'cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
titles=['窗边桌椅 · 固定镜头','湖面云隙光 · 固定镜头','绿发女子向镜头微笑','双手合拢的老人微笑','企鹅沿海滩行走','背包行人走向亮处','红色跑车扬起沙尘','巨浪拍打灯塔 · 镜头左摇','商场长廊中的人群','珊瑚礁上方的鱼群']
notes=['观察直线边缘是否漂移，光照是否闪烁','观察发丝、牙齿、眼角与手指的稳定性','观察步态与轮廓，留意移动主体与背景的交界','观察沙尘、浪花的拖影，以及镜头移动时的形变','检查小目标是否粘连或消失，密集纹理是否闪烁']
page="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Wan2.2 · I2V 评测集 v2</title>
<style>
*{box-sizing:border-box}body{background:#f4f5f1;color:#152d2b;font:16px/1.55 system-ui,sans-serif;margin:auto;max-width:1160px;padding:3vw}h1{font-size:clamp(24px,4vw,42px);letter-spacing:-1px;margin:6px 0}h2{font-size:21px;margin:0}header{border-bottom:1px solid #9db3ab;padding-bottom:18px}aside{display:flex;align-items:center;gap:18px;margin:28px 0 14px}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}article{overflow:hidden;border-radius:14px;background:white;border:1px solid #dde5e0}img{width:100%;aspect-ratio:16/9;display:block}div{padding:16px 20px}b,small{color:#007060;font-size:13px;letter-spacing:1px}b{margin-right:12px}p{margin:4px 0 0;color:#425553}a{color:#006451}footer,aside span{color:#526866;font-size:14px}footer{margin:32px 0}nav{margin:14px 0 0;font-size:14px}nav a{margin-right:18px}nav a:hover{color:#091e1a}h2{scroll-margin-top:18px}@media(max-width:660px){section{grid-template-columns:1fr}aside{display:block}body{padding:5vw}}
</style></head><body><header><small>WAN2.2 A14B　 /　 VBENCH-I2V　 /　 V2</small>
<h1>图生视频评测集 · 10 组输入</h1>
<p>1280 × 720　 ·　81 帧　 ·　16 fps　 ·　Seed 42</p><nav>"""
page+=''.join(f'<a href="#g{k}">{g}</a>' for k,g in enumerate(groups))+'</nav></header>'
for k,g in enumerate(groups):
 page+=f'<aside><h2 id="g{k}">0{k+1}　{g}</h2><span>{notes[k]}</span></aside><section>'
 for i in [2*k,2*k+1]:
  r=rows[i]
  img=r['image_path']
  page+=f'<article><a href="{img}" title="查看 1280 × 720 参考图"><img src="{img}" alt="{titles[i]}"></a><div><b>{r["id"].upper()}</b><strong>{titles[i]}</strong><p lang="en">{html.escape(r["prompt"])}</p></div></article>'
 page+='</section>'
page+='<footer>点击图片查看原尺寸。来自 <a href="https://github.com/Vchitect/VBench/tree/master/vbench2_beta_i2v">VBench-I2V</a> 的图文对，英文为实际输入，中文为场景说明。分组根据输入内容划分，运动幅度待基线验证。<a href="cases.jsonl">查看清单和来源</a></footer></body></html>'
(dest/'index.html').write_text(page)
(dest/'README.md').write_text("""# Wan2.2 A14B · I2V 固定评测集 v2

打开 index.html 预览 10 组图文输入。沿用 1280 × 720、81 帧、16 fps、seed 42。五类各两例，分组来自人工筛选，实际运动幅度待生成后验证。仅用于工程回归，不代表完整 VBench 得分。

cases.jsonl 每行一个 I2V 用例。image_path 相对本目录，prompt 为 VBench-I2V 英文原文。source 记录元数据文件、从零开始的数组下标、原图链接与 SHA-256。16∶9 裁图经 FFmpeg Lanczos 缩放至 1280 × 720 RGB PNG。

本版替代 wan22-5x2-v1，全部参考图与提示词已更换。结果目录请按版本分开，避免同名 ID 覆盖旧数据。每轮用相同的 10 个输入分别记录生成耗时、最终 latent 和视频，汇总平均耗时和最慢用例。优化版与相同四步蒸馏权重的稠密基线对比。
""")
files=sorted([dest/'README.md',dest/'cases.jsonl',dest/'index.html']+[dest/x['image_path'] for x in rows])
sums=dest/'SHA256SUMS'
sums.write_text(''.join(digest(f)+'  '+str(f.relative_to(dest))+'\n' for f in files))
with ZipFile(dest.with_suffix('.zip'),'w',ZIP_STORED) as z:
 for f in files+[sums]:z.write(f,arcname=str(f.relative_to(dest.parent)))
print(digest(dest.with_suffix('.zip')))
