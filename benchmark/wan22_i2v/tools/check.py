"""Stage 0.2. Run inside wan22-i2v with CUDA_VISIBLE_DEVICES empty."""
from pathlib import Path
from collections import Counter
import cv2,sys,json,math,hashlib,subprocess,torch
p=Path(sys.argv[1])
inp=json.loads((p/'input.json').read_text())
case=inp['case']
video=p/'video.mp4'
result={'case':case['id'],'input_sha256':case['image_sha256'],'run':p.name}
dist=p.name.startswith('distill')
count=4 if dist else 40
args=json.loads(next(line.split('server_args: ',1)[1] for line in (p/'run.log').read_text(errors='replace').splitlines() if 'server_args: {' in line))
result['config']={k:args.get(k) for k in ['num_gpus','sp_degree','ulysses_degree','cfg_parallel_degree','ring_degree','enable_cfg_parallel','dit_layerwise_offload','text_encoder_cpu_offload','vae_cpu_offload','component_quantizations','component_weights_paths','attention_backend','cache_dit_config','enable_breakable_cuda_graph','enable_torch_compile']}
assert args['ulysses_degree']==(4 if dist else 2) and args['enable_cfg_parallel']==(not dist)
result['per_rank']=[]
for rank in range(4):
 rows=[json.loads(line) for line in (p/f'rank{rank}.jsonl').read_text().splitlines()]
 def events(name):return [r for r in rows if r['event']==name]
 sch,=events('schedule')
 fwd=events('forward')
 steps=events('step')
 t=[r['t'] for r in steps]
 assert len(t)==len(fwd)==len(sch['steps'])==count and t==sch['steps']
 assert all(r['shape']==[1,36,21,90,160] for r in fwd)
 assert sch['boundary']==900 and sch['shift']==5 and sch['cfg']==(not dist)
 assert all(s['cfg_scale']==(1 if dist else 3.5) for s in steps)
 experts=['high' if t0>=900 else 'low' for t0 in t]
 assert [r['expert'] for r in steps]==[r['phase'] for r in fwd]==experts
 if dist:
  assert all(abs(a-b)<1e-3 for a,b in zip(t,[1000,937.5,2500/3,625]))
  assert sch['scheduler']=='LightX2VFourStep'
 else:assert sch['scheduler']=='FlowUniPCMultistepScheduler'
 if rank==0:result['schedule']=sch
 else:assert t==result['schedule']['steps']
 qc={}
 for r in events('model'):
  # Historical records captured module defaults before the first forward.
  # Request-time flags supersede those defaults in WanTransformer3DModel.
  assert '--enable-teacache' not in inp['args'] and '--enable-cache-dit' not in inp['args']
  if 'request_teacache' in r:assert not r['request_teacache']
  qc[r['phase']]={'attention':r['attention'],'projections':{k:v[:2] for k,v in r['weights'].items() if len(v[2])==2}}
 post=events('post_forward')
 if post or dist:assert len(post)==count and not any(r['teacache'] for r in post)
 result['teacache_evidence']='post-forward' if post else 'CLI default false; no request override; module initial flag not used'
 fp8=events('fp8_self')
 result['per_rank'].append(dict(rank=rank,steps=Counter(experts),linear=qc,fp8_self_calls=len(fp8),fp8_shapes=sorted(set(str(r['shape']) for r in fp8)),fallbacks=Counter(r['reason'] for r in events('fallback'))))
 assert len(qc)==2
 if dist:
  assert len(fp8)>=160 and sum(r['shape'][1] for r in fp8)==1600,('FP8 self-attention count',len(fp8))
  assert not events('fallback')
  if p.name.startswith('distill-i2v'):
   for q in qc.values():
    for key in ['to_q','to_k','to_v','to_out','ffn.fc_in','ffn.fc_out']:
     pair=q['projections']['blocks.0.'+key]
     assert pair[0].startswith('torch.float8') and 'fp8' in pair[1].lower(),(key,pair)
x=torch.load(p/'latent.pt',map_location='cpu',weights_only=True)
assert list(x.shape)==[1,16,21,90,160] and torch.isfinite(x).all() and x.float().std().item()>0
result['latent']={'shape':list(x.shape),'dtype':str(x.dtype),'std':x.float().std().item(),'mean':x.float().mean().item()}
cap=cv2.VideoCapture(str(video))
frames=[]; n=0
fps=cap.get(cv2.CAP_PROP_FPS)
while True:
 ok,frame=cap.read()
 if not ok:break
 assert frame.shape==(720,1280,3)
 if n in (0,20,40,60,80): frames.append(cv2.resize(frame,(320,180),interpolation=cv2.INTER_AREA))
 n+=1
cap.release()
assert n==81 and fps==16,(n,fps)
ref=cv2.imread('/cases/'+case['image_path'])
ref=cv2.resize(ref,(320,180),interpolation=cv2.INTER_AREA)
result['video']=dict(width=1280,height=720,frames=n,fps=fps,sha256=hashlib.sha256(video.read_bytes()).hexdigest(),first_frame_mae=float(cv2.absdiff(ref,frames[0]).mean()),motion_mae=float(cv2.absdiff(frames[0],frames[-1]).mean()))
assert cv2.imwrite(str(p/'frames.jpg'),cv2.vconcat([cv2.hconcat([ref]+frames[:2]),cv2.hconcat(frames[2:])]))
(p/'verified.json').write_text(json.dumps(result,indent=2))
print(p.name,result['latent'],result['video'],result['per_rank'][0])
