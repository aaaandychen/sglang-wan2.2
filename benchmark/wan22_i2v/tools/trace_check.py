"""Export a minimal kernel audit from Nsight Systems. Do not add per-rank times."""
import sys,json,sqlite3,subprocess
from pathlib import Path
p=Path(sys.argv[1]).resolve()
db=p/'trace.sqlite'
if not db.exists():
 subprocess.run(['nsys','export','--type','sqlite','--output',str(db),str(p/'trace.nsys-rep')],check=True)
con=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
kernel_rows=con.execute('''SELECT k.deviceId, sn.value, dn.value, count(*)
 FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds sn ON k.shortName=sn.id JOIN StringIds dn ON k.demangledName=dn.id
 GROUP BY k.deviceId,k.shortName,k.demangledName ORDER BY count(*) DESC''').fetchall()
assert kernel_rows
report={}
for device,short,name,count in kernel_rows:
 x=report.setdefault(device,{'self_fp8':0,'kernels':[]})
 if 'fp8_attention_sm120' in name.lower() or 'fp8_attention_sm120' in short.lower():x['self_fp8']+=count
 if any(i in name.lower() for i in ['fp8','e4m3','f8f8','scaled_mm','sm120','blockscaled','cutlass','gemm','flash_fwd']):
  x['kernels'].append({'name':name[:650],'short':short[:120],'calls':count})
(p/'kernels.json').write_text(json.dumps(report,indent=2))
print('SM120 attention launches',[(k,x['self_fp8']) for k,x in report.items()])
for k in next(iter(report.values()))['kernels'][:15]: print(k['calls'],k['name'][:146])
