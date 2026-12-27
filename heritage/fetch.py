"""Retrieve the undistorted FUNES photographic captures with verified byte ranges."""
import os,sys,hashlib,json,subprocess,concurrent.futures as f,time,zipfile
from pathlib import Path
root=Path(os.environ.get('ARCHIVE_DIR','/tmp/heritage'));root.mkdir(exist_ok=True,parents=True)
api='https://huggingface.co/api/datasets/FUNESWORLD/open-3d-architecture-dataset/tree/main/pinhole_1600'
base='https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset/resolve/main/'
if not (root/'funes.json').exists():subprocess.check_call(['curl','-fsSL',api,'-o',root/'funes.json'])
info={Path(d['path']).stem:d for d in json.loads((root/'funes.json').read_text())}
CH=12*1024*1024
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as file:
  for block in iter(lambda:file.read(CH),b''):h.update(block)
 return h.hexdigest()
def fetch(name):
 d=info[name];size=d['size'];final=root/(name+'.zip')
 if final.exists() and final.stat().st_size==size and digest(final)==d['lfs']['oid']:return
 temp=root/(name+'.parts');temp.mkdir(exist_ok=True)
 def chunk(i):
  a=i*CH;b=min(a+CH,size)-1;p=temp/str(i)
  if p.exists() and p.stat().st_size==b-a+1:return p
  for retry in range(6):
   out=p.with_suffix('.tmp')
   code=subprocess.run(['curl','-fsSL','--connect-timeout','20','--max-time','150','-r',f'{a}-{b}',base+d['path']+['','?download=true'][retry%2],'-o',out]).returncode
   if code==0 and out.stat().st_size==b-a+1:
    out.rename(p);return p
   time.sleep(2+retry)
  raise RuntimeError((name,i))
 with f.ThreadPoolExecutor(4) as pool:parts=list(pool.map(chunk,range((size+CH-1)//CH)))
 dig=hashlib.sha256()
 with final.open('wb') as w:
  for p in parts:
   buf=p.read_bytes();w.write(buf);dig.update(buf)
 if dig.hexdigest()!=d['lfs']['oid']:raise RuntimeError('digest failed '+name)
 for p in parts:p.unlink()
 temp.rmdir()
 print('verified',name,size,len(zipfile.ZipFile(final).namelist()),flush=True)
with f.ThreadPoolExecutor(3) as pool:
 for fut in f.as_completed([pool.submit(fetch,name) for name in sys.argv[1:]]):
  fut.result()
