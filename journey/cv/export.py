from pathlib import Path
from pptx import Presentation
from pptx.util import Inches
from lxml import etree
from zipfile import ZipFile
from PIL import Image
import json
d=Path('/tmp/fc/cv')
src=Path('journey/cv')
out=Path('demo')
notes=json.loads((src/'notes.json').read_text())
pr=Presentation()
pr.slide_width=Inches(13+1/3)
pr.slide_height=Inches(7.5)
pr.core_properties.title='方寸之间｜从图案魔方到多视图三维重建'
pr.core_properties.author='Cube 3D'
ids=[1,2,3,5,6,7,8,9,10,11,12]
timing=[20,35,30,45,35,40,35,40,25,15,40]
assert sum(timing)==360
aux={1:'角点旁的参考照片来自 Cemrecan Yurtman / Unsplash。四点顺序为左上、右上、右下、左下。取样窗口为校正图中每格中央 40 × 40 像素。',2:'放映时点击画面播放 3 秒重排。演示用高清图块以便投影观看，模型输入为每块 96 × 96 RGB。',3:'训练中解冻 DINOv2 最后两层。中心朝向、棱块位置和角块位置分阶段求解，并检查翻转、扭转与排列奇偶性。',4:'幻灯片是本次真实解法的终点。上方动作按顺序为求解器输出。HTML 版可用空格播放完整转层。',5:'42/48 = 87.5%，46/48 ≈ 95.8%。这是相同数据、相同整颗成功标准下的描述性对照。没有单独测量每个学习模块的独立贡献。',6:'单目相对深度经过平滑和范围归一化，竖向比例为显示效果调整。',7:'先通过几何一致性融合深度，再用 Poisson 重建网格，按可见性投影原始照片。古桥共融合 3,737,275 个点。',8:'PSNR 19.97 dB 对应画面中这一个视角，在模型有效投影区域内计算，并非五张的均值。照片与网格均沿用数据集相机标定。',9:'放映时点击画面播放 5.5 秒穿行。天空是中性渐变背景。轨迹在完整桥体上通过了线段与三角面相交检查。',10:'六个数字模型按各自尺度归一化。外部建筑几何未做实体转层碰撞验证。地图中有六个实景重建，其余地点是地理邮戳浮雕。'}
times=0
def ts(x):return str(x//60)+':'+str(x%60).zfill(2)
intro=['# 方寸之间 · 六分钟课堂版','', '在 PowerPoint 放映模式点击第 3、10 页的画面播放内嵌片段。离线 HTML 按左右键翻页，空格演示，F 全屏，N 查看讲稿。','']
for j,(title,text,action) in enumerate(notes):
 t0=ts(times);times+=timing[j];t1=ts(times)
 text=text.replace('按空格看六张图如何重新组成。','现在看六张图如何重新组成。').replace('按空格播放本次求解器返回的序列。','屏幕下方是本次求解器返回的序列。').replace('按空格看侧面。','把视角移到侧面。').replace('用空格切换点云和网格。','右侧是完成纹理投影后的网格。').replace('按空格切换到下一个视角。','')
 note=f'{t0} – {t1}　{title}\n\n'+text
 if j in aux: note+='\n\n讲者提示　'+aux[j]
 intro+=['## '+note,'']
 s=pr.slides.add_slide(pr.slide_layouts[6])
 poster=str(d/f'{ids[j]:02d}.jpg')
 assert Image.open(poster).size==(1920,1080)
 if j in (2,9):
  sp=s.shapes.add_movie(str(d/f'{j}.mp4'),0,0,pr.slide_width,pr.slide_height,poster_frame_image=poster,mime_type='video/mp4')
 else:sp=s.shapes.add_picture(poster,0,0,width=pr.slide_width,height=pr.slide_height)
 sp.name=title
 s.notes_slide.notes_text_frame.text=note
credits="""## 数据与方法出处

- [FUNES.WORLD Research Team](https://funes.world/datasets/open-3d-architecture) 提供的去畸变照片与相机标定，使用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 授权。加工包括裁切、拼图、深度估计、多视图重建、纹理烘焙和相机运动。
- 手持照片来自 [Cemrecan Yurtman / Unsplash](https://unsplash.com/photos/a-person-holding-a-rubik-cube-in-their-hand-WMhJYL-cVZU)。照片经项目角点模型推理、人工校准与单应变换。
- 项目内的实现与复核资料见 journey/cv/trial.json、journey/cv/pose.json、src/picture_encoder.py、src/picture_cube_solver.py、scripts/benchmark_relief.py、.cube-local/eval_holdout.log、heritage/data/cend.json 和 heritage/data/cend_held.json。
- 课堂中的手持照片用于演示单面识别，盲拼以数字切片为输入。多视图重建独立使用完整标定图集。主讲环节可在六面建筑魔方处结束，百站地图为课后扩展。"""
intro.append(credits)
pr.slides[-1].notes_slide.notes_text_frame.text+='\n\n'+credits
(out/'CV_Bridge_讲稿.md').write_text('\n'.join(intro))
pr.save(out/'CV_Bridge.pptx')
p=Presentation(out/'CV_Bridge.pptx')
assert len(p.slides)==11 and all(len(s.notes_slide.notes_text_frame.text)>60 for s in p.slides)
with ZipFile(out/'CV_Bridge.pptx') as a:
 assert a.testzip() is None
 for f in a.namelist():
  if f.endswith(('.xml','.rels')):etree.fromstring(a.read(f))
 assert len([f for f in a.namelist() if f.endswith('.mp4')])==2
print('Verified 11 slides, all notes, XML and 2 embedded videos.')
