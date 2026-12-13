import os
from pathlib import Path

tools = Path(__file__).resolve().parents[2] / ".local" / "vbench"
data = os.environ.get("WAN_VBENCH_ROOT")
if not data:
    root = os.environ.get("WAN_DATA_ROOT") or (tools.parent / "data-root").read_text().strip()
    data = Path(root) / "experiments/wan22-vbench"
data = Path(data)
os.chdir(data / "source")

import json,hashlib,subprocess,struct,sys,html
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
dest=Path('../wan22-5x2-v1')
(dest/'images').mkdir(parents=True,exist_ok=True)
ff=next((tools / 'bin/imageio_ffmpeg/binaries').glob('ffmpeg-linux*'))
t_idx=[50,179,302,670,771]
i_idx=list(map(int,sys.argv[1:]))
assert len(i_idx)==5
groups=['近静态','人脸表情','中等运动','大运动与运镜','多主体与细纹理']
checks=['平静水面与远景是否出现抖动或亮度跳变','眼睛、嘴角和牙齿在表情变化中是否稳定','观察步态、四肢边缘与背景的相对运动','主体快速位移时是否出现拖影、撕裂或跳帧','检查细密纹理闪烁、遮挡和主体粘连']
files=['VBench_full_info.json','vbench2_i2v_full_info.json']
paths=['vbench/','vbench2_beta_i2v/']
rows=[]
for mode,idxs,fn,p in zip(['t2v','i2v'],[t_idx,i_idx],files,paths):
 data=read(fn)
 for k,j in enumerate(idxs):
  r=data[j]; key=f'{mode}-{k+1:02}'
  row=dict(id=key,task=mode,category=groups[k],prompt=r['prompt_en'],seed=42,width=1280,height=720,num_frames=81,fps=16,image_path=None)
  src=dict(url='https://github.com/Vchitect/VBench/blob/master/'+p+fn,metadata_sha256=sha(Path(fn)),index_zero_based=j,dimension=r['dimension'])
  if mode=='i2v':
   f=Path('candidates')/f'{j}.jpg'
   url=f.with_suffix('.url').read_text()
   info=next(x for x in read('dctree.json') if x['path']=='crop/16-9/'+r['image_name'])
   assert sha(f)==info['lfs']['oid'],(j,sha(f),info)
   src.update(image_name=r['image_name'],image_url=url,original_sha256=sha(f))
   row['image_path']='images/'+key+'.png'
   out=dest/row['image_path']
   subprocess.run([str(ff),'-nostdin','-loglevel','error','-y','-i',str(f),'-vf','scale=1280:720:flags=lanczos,setsar=1','-frames:v','1','-pix_fmt','rgb24',str(out)],check=True)
   assert struct.unpack('>IIBB',out.read_bytes()[16:26])==(1280,720,8,2)
   row.update(image_sha256=sha(out))
  row['source']=src
  rows.append(row)
  print(key,j,row['prompt'])
(dest/'cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
e=html.escape
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Wan2.2 · 评测输入</title>
<style>
*{box-sizing:border-box}body{background:#f3f4f2;color:#142925;font:16px/1.55 system-ui,sans-serif;margin:auto;max-width:1080px;padding:3vw}h1{line-height:1.2;font-size:clamp(24px,4vw,39px);margin:8px 0}h2{margin:0 0 3px;font-size:22px}b,small{color:#007363;font-size:13px;letter-spacing:1px}article{display:grid;grid-template-columns:46% 1fr;gap:24px;background:white;padding:18px;border-radius:15px;margin:18px 0;align-items:center}img{width:100%;border-radius:9px;display:block}p{margin:2px 0 10px}aside{color:#536662;font-size:14px;margin-bottom:12px}a{color:#006451}footer{font-size:14px;color:#536662}@media(max-width:700px){article{grid-template-columns:1fr;gap:12px}}</style>
<small>WAN2.2 A14B &nbsp; / &nbsp; V1 &nbsp; / &nbsp; 固定输入</small>
<h1>视频生成评测 · 五组场景</h1>
<p>1280 × 720　·　81 帧　·　16 fps　·　Seed 42</p>
<aside>每组独立测试文生视频和图生视频。点击图片查看 I2V 输入原尺寸，T2V 只使用文字。场景分类基于输入，实际运动幅度需用基线视频确认。</aside>"""
for k,(a,b) in enumerate(zip(rows[:5],rows[5:])):
 img=b['image_path']
 page+=f'''<article><a href="{img}"><img width="1280" style="height:auto" src="{img}" alt="{e(b['prompt'])}"></a><div><h2>0{k+1}　{groups[k]}</h2><aside>{checks[k]}</aside><b>T2V-{k+1:02}</b><p lang="en">{e(a['prompt'])}</p><b>I2V-{k+1:02}</b><p lang="en">{e(b['prompt'])}</p></div></article>'''
page+='''<footer>提示词保留 <a href="https://github.com/Vchitect/VBench">VBench</a> 与 <a href="https://github.com/Vchitect/VBench/tree/master/vbench2_beta_i2v">VBench-I2V</a> 英文原文。参考图来自 16∶9 裁图集，按比例缩至 720p。<a href="cases.jsonl">查看输入清单与来源</a></footer></html>'''
(dest/'index.html').write_text(page)
(dest/'README.md').write_text('''# Wan2.2 固定回归用例 v1

用浏览器打开 index.html 查看全部输入。cases.jsonl 每行一例，前五行为 T2V，后五行为 I2V。image_path 相对本目录。每组按题材配对，两条独立运行。prompt 原文的来源与从零开始的行索引记录在 source 字段。参考图使用 VBench-I2V 16∶9 裁图，FFmpeg Lanczos 缩至 1280×720，保存为 RGB PNG。

各方案使用相同的 81 帧、16 fps、seed 42 和提示词。按任务分别报告五条的平均耗时及最慢用例。以同任务、同四步蒸馏权重的稠密结果为参照，逐帧比较 PSNR、SSIM 和 LPIPS，并排检查闪烁、面部和运动伪影。场景名描述预期内容，实际运动和块保留率需由运行结果验证。本集合用于工程回归，不代表完整 VBench 得分。
''')
(dest/'SHA256SUMS').write_text(''.join(sha(f)+'  '+str(f.relative_to(dest))+'\n' for f in sorted(dest.rglob('*')) if f.is_file() and f.name!='SHA256SUMS'))
