import json,time,sys,urllib.parse as u,re,pathlib,concurrent.futures as f
from bs4 import BeautifulSoup
sys.path.insert(0,'continuum/atlas')
from photos import dl
cache=pathlib.Path("/tmp/globe/licenses")
def get(k):
 i=k.stem;src=k.read_text();name=src.split('/')[-2 if '/thumb/' in src else -1]
 url='https://commons.wikimedia.org/wiki/File:'+name
 a={'file':u.unquote(name),'source':url,'thumbnail':src}
 p=cache/f'{i}.credit'
 if dl(url,p):
  soup=BeautifulSoup(p.read_bytes(),'html.parser')
  au=soup.select_one('#fileinfotpl_aut')
  if au and au.find_next_sibling('td'):a['author']=' '.join(au.find_next_sibling('td').stripped_strings)[:210]
  x=soup.select_one('.licensetpl_short')
  if x:a['license']=x.get_text(strip=True)
  x=soup.select_one('.licensetpl_link')
  if x:a['license_url']=x.get_text(strip=True)
 time.sleep(1.45);return i,a
with f.ThreadPoolExecutor(3) as pool:
 data=dict(pool.map(get,cache.glob('*.url')))
 print(len(data),sum('license' in a for a in data.values()))
 pathlib.Path('continuum/atlas140/credits.json').write_text(json.dumps(data,ensure_ascii=False,indent=1))
