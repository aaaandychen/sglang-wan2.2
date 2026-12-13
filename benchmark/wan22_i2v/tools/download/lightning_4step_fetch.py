import concurrent.futures, hashlib, json, os, pathlib, subprocess, time, urllib.request
root = pathlib.Path(os.environ.get("WAN_DATA_ROOT") or (pathlib.Path(__file__).resolve().parents[2] / ".local/data-root").read_text().strip()) / "Wan2.2-Lightning"
base = 'https://www.modelscope.cn/api/v1/models/lightx2v/Wan2.2-Lightning'
dirs = ['Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0', 'Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1']
names = [d + '/' + slot + '_noise_model.safetensors' for d in dirs for slot in ('high','low')]
with urllib.request.urlopen(base+'/repo/files?Revision=master&Recursive=true',timeout=30) as resp:
    files = {f['Path']: f for f in json.load(resp)['Data']['Files']}
assert all(files[n]['Size'] > 1000000000 and len(files[n]['Sha256']) == 64 for n in names)
def check(path, meta):
    if not path.is_file() or path.stat().st_size != meta['Size']: return False
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(4*1024*1024), b''): digest.update(part)
    return digest.hexdigest() == meta['Sha256']
def download(name):
    meta=files[name]
    path=root/name
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if not check(path,meta): raise ValueError('unexpected existing file '+name)
        print('OK existing',name,flush=True)
        return
    tmp=path.with_suffix('.safetensors.part')
    urls=[base+'/repo?Revision=master&FilePath='+name,'https://modelscope.cn/models/lightx2v/Wan2.2-Lightning/resolve/master/'+name,'https://hf-mirror.com/lightx2v/Wan2.2-Lightning/resolve/main/'+name]
    for i in range(12):
        if not tmp.exists() or tmp.stat().st_size < meta['Size']:
            print('Attempt',i+1,name,flush=True)
            subprocess.run(['curl','-fsSL','--connect-timeout','12','--speed-time','30','--speed-limit','10240','--max-time','600','-C','-','-o',str(tmp),urls[i%len(urls)]])
        if check(tmp,meta):
            tmp.replace(path)
            print('SHA256 OK',name,meta['Size'],meta['Sha256'],flush=True)
            return
        if tmp.exists() and tmp.stat().st_size >= meta['Size']:
            tmp.rename(tmp.with_suffix('.bad-'+str(time.time_ns())))
        time.sleep(2)
    raise RuntimeError(name)
with concurrent.futures.ThreadPoolExecutor(4) as workers:
    list(workers.map(download,names))
print('COMPLETE',flush=True)
