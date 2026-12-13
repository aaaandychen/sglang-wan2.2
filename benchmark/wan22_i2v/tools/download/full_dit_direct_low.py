import concurrent.futures as cf
import sys,os,pathlib,urllib.request,urllib.parse,json,time,hashlib,struct,threading,fcntl
root=pathlib.Path(os.environ.get("WAN_DATA_ROOT") or (pathlib.Path(__file__).resolve().parents[2] / ".local/data-root").read_text().strip())
work = pathlib.Path(__file__).resolve().parents[2] / ".local" / "downloads"
work.mkdir(parents=True, exist_ok=True)
repo=sys.argv[1]
names=sys.argv[2:]
assert all('/' not in n and n.endswith('.safetensors') for n in names)
folder=root/repo
folder.mkdir(exist_ok=True)
lock=(work/(repo+'.lock')).open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
base='https://www.modelscope.cn/api/v1/models/lightx2v/'+repo
def request(url,headers={}):
    return urllib.request.urlopen(urllib.request.Request(url,headers=headers), timeout=30)
for attempt in range(6):
    try:
        with request(base+'/repo/files?Revision=master&Recursive=true') as resp:
            files={f['Path']: f for f in json.load(resp)['Data']['Files']}
        break
    except Exception:
        if attempt==5: raise
        time.sleep(4)
chunk=128*1024*1024
def report(*a):
    print(' '.join([time.strftime('%F %T'),*map(str,a)]),flush=True)
def run(name):
    meta=files[name]
    size=meta['Size']
    sha=meta['Sha256']
    assert size>1000000000 and len(sha)==64
    path=folder/name
    tmp=folder/(name+'.part')
    track=work/(sha+'.ranges')
    count=(size+chunk-1)//chunk
    done=set(map(int,track.read_text().split())) if track.exists() and tmp.exists() and tmp.stat().st_size==size else set()
    guard=threading.Lock()
    def load(i):
        if i in done: return
        lo=i*chunk
        end=min(size,lo+chunk)-1
        for attempt in range(14):
            try:
                url=[base+'/repo?Revision=master&FilePath='+name,'https://modelscope.cn/models/lightx2v/'+repo+'/resolve/master/'+name][attempt%2]
                with request(url,{'Range':f'bytes={lo}-{end}'}) as resp:
                    if resp.status!=206 or resp.headers.get('Content-Range')!=f'bytes {lo}-{end}/{size}':
                        raise ValueError('range mismatch')
                    while lo<=end:
                        data=resp.read(min(4194304,end-lo+1))
                        if not data: raise EOFError()
                        written=os.pwrite(fd,data,lo)
                        if written!=len(data): raise OSError('short write')
                        lo+=written
                with guard:
                    with track.open('a') as log: print(i,file=log)
                    done.add(i)
                    if len(done)%2==0 or len(done)==count: report(name,len(done),count)
                return
            except Exception as e:
                report('retry',i,attempt,type(e).__name__,getattr(e,'code',''))
                if lo>end:lo=i*chunk
                time.sleep(min(12,1+attempt))
        raise RuntimeError((name,i))
    if not path.exists():
        report('start',name,size,sha,len(done))
        fd=os.open(tmp,os.O_CREAT|os.O_RDWR,0o644)
        try:
            os.ftruncate(fd,size)
            with cf.ThreadPoolExecutor(max_workers=2) as ex: list(ex.map(load,range(count)))
            os.fsync(fd)
        finally:os.close(fd)
    target=path if path.exists() else tmp
    report('checking',name)
    assert target.stat().st_size==size
    sha256=hashlib.sha256()
    with target.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        assert 0<n<100000000
        header=json.loads(f.read(n))
        header.pop('__metadata__',None)
        assert max(x['data_offsets'][1] for x in header.values())+8+n==size
        f.seek(0)
        for buf in iter(lambda:f.read(8*1024*1024),b''):sha256.update(buf)
    if sha256.hexdigest()!=sha: raise ValueError('SHA mismatch '+name)
    if target==tmp: tmp.rename(path)
    report('VERIFIED',name,sha,len(header),sorted(set(v['dtype'] for v in header.values())))
with cf.ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(run,names))
report('COMPLETE',repo)
