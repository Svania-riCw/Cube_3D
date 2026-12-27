"""Build the user-facing index and check that all sight identifiers are stable."""
from pathlib import Path
import csv,json
A=Path('continuum/atlas')
places=json.loads((A/'catalog.json').read_text());checks=json.loads((A/'validation.json').read_text())
old=json.loads(Path('postmark/sites.json').read_text())
terrain={8,16,27,33,38,43,46,48,63,64,67,79,88,89,97}
assert all((s['id'],s['n'])==(q['id'],q['n']) for s,q in zip(places[:100],old))
with open('demo/CUBE_Atlas.csv','w',encoding='utf-8-sig',newline='') as fd:
 w=csv.writer(fd);w.writerow(['图鉴编号','分组','名称','所在地','纬度','经度','几何来源','输入照片数','跨图深度融合像素数','三角面数','切片数','模型相对路径','资料页'])
 for i,s in enumerate(places):
  k=s['model'];v=checks[k]
  kind={'laser':'激光点云','mvs':'多视角摄影测量','inferred':'照片推断'}[s['kind']]
  if s['kind']=='inferred':kind+=(' · 相对地形' if i in terrain else ' · 轮廓补全')
  w.writerow([i+1,'原图鉴' if i<100 else '扩展',s['n'],s['c'],s['lat'],s['lon'],kind,s.get('views',''),s.get('fused',''),v['triangles'],len(v['blocks']),v['path'][5:],s['url']])
  if s['kind']=='inferred':
   f=A/'records'/f'{k}.json';meta=json.loads(f.read_text())
   meta['geometry']='relative terrain with projected image' if i in terrain else 'volumetric completion from depth and silhouette'
   if i in terrain:meta['method']='DA3-LARGE perspective depth estimation, ground-plane fit and relative terrain surface'
   meta['attributionKeys']=s['refs']
   f.write_text(json.dumps(meta,ensure_ascii=False,indent=1))
print('Original',sum(checks[s['model']]['triangles'] for s in places[:100]),'Total',sum(x['triangles'] for x in checks.values()))
