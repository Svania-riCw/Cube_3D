"""Package calibrated, full-resolution fusion outputs separately from the web exhibit."""
from pathlib import Path
import os,json,zipfile
from plyfile import PlyData
from cloud import N
base=Path(__file__).resolve().parent
d=base.parent/'demo'
dest=d/'Heritage_Clouds.zip'
tmp=dest.with_suffix('.partial')
count=0
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 z.writestr('README.txt','''世界遗迹 · 稠密点云

每个场景的 fused.ply 是多视图深度融合后的全场点云，含位置、法线与 RGB。
可直接导入 CloudCompare 或 MeshLab，按点颜色显示。坐标沿用各自数据集的相机标定坐标系。
这些文件保留了裁切前的街区和离群点，尺寸、方向与魔方 GLB 不同。
sites.json 保存中心、旋转角和街区宽度。用旋转矩阵 Rz(-angle) 作用于点减中心的差，再除以 width/3，得到切格前局部坐标。
底特律天文台在装配时额外绕 Z 轴旋转 180°。选用照片列在 selected.json，场景来源和算法参数见 scene.json。
本包只含点云与参数，另有 Heritage_Package.zip 提供交互展览与网格。

FUNES.WORLD Research Team · Open 3D Architecture Dataset
https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset
经 CUDA PatchMatch 多视图重建与立体融合。衍生数据按 CC BY-NC 4.0 非商业使用，请保留署名与变更说明。
https://creativecommons.org/licenses/by-nc/4.0/
''')
 z.write(base/'sites.json','sites.json')
 for s in ['yuh','seli','cend','fulle','det','sri']:
  meta=base/'data'/(s+'.json')
  m=json.loads(meta.read_text())
  name=m['name']
  source=N/name
  pts=len(PlyData.read(source/'fused.ply')['vertex'])
  assert pts==m['points']
  assert json.loads((source/'selected.json').read_text())==json.loads((base/'data'/(s+'_views.json')).read_text())
  count+=pts
  for file in ['fused.ply','selected.json']:z.write(source/file,name+'/'+file)
  z.write(meta,name+'/scene.json')
with zipfile.ZipFile(tmp) as z:
 assert z.testzip() is None and len(z.namelist())==20
tmp.replace(dest)
print(dest,count,dest.stat().st_size)
