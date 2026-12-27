from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,json,re,sys,urllib.parse as u
root=Path(__file__).parent
out=root/'shots'
cache=Path('/tmp/pixel/wiki');cache.mkdir(exist_ok=True,parents=True)
def dl(link,file):
 if file.exists() and file.stat().st_size>400:return True
 tmp=file.with_suffix('.part')
 if subprocess.call(['curl','-fsL','--connect-timeout','6','--max-time','22','-A','Cube3D/1.0 (university CV project)',link,'-o',tmp])==0 and tmp.stat().st_size>400:
  tmp.replace(file);return True
def get(pair):
 import time;time.sleep(.6)
 i,k=pair
 if (out/f'{i}.jpg').exists():return
 f=cache/f'{i}.json'
 if dl('https://en.wikipedia.org/api/rest_v1/page/summary/'+u.quote(k,safe=',()_'),f):
  a=json.loads(f.read_bytes())
  im=a.get('thumbnail',{}).get('source','').split('?')[0]
  if im and '.svg' not in im.lower():
   urls=[im.replace('thumb.wikimedia','upload.wikimedia'),im]
   if 'originalimage' in a:urls.append(a['originalimage']['source'].split('?')[0])
   for url in urls:
    if dl(url,cache/f'{i}.img'):
     import PIL.Image as Image
     p=Image.open(cache/f'{i}.img');p.thumbnail((520,390));p.convert('RGB').save(out/f'{i}.jpg',quality=91)
     (cache/f'{i}.url').write_text(url)
     print(i,k,p.size,flush=True);return
 print('miss',i,k,flush=True)
if __name__=='__main__':
 a=list(enumerate((root/'titles.txt').read_text().splitlines(),6));assert len(a)==94
 with ThreadPoolExecutor(2) as e:list(e.map(get,a))
