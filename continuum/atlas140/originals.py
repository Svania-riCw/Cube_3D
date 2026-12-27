"""Package the original hundred models and their evidence, without the player."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

atlas = Path("continuum/atlas")
demo = Path("demo")
sites = json.loads((atlas / "catalog.json").read_text())[:100]
assert [s["id"] for s in sites] == list(range(100))
entries = json.loads((atlas / "validation.json").read_text())
credits = json.loads((atlas / "credits.json").read_text())
used = {key for s in sites for key in [s["shot"], *s.get("refs", [])]}
assert all(key in credits for s in sites if s["kind"] != "mvs"
           for key in [s["shot"], *s.get("refs", [])])
with (demo / "CUBE_Atlas.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.reader(stream))[:101]
out = io.StringIO()
csv.writer(out).writerows(rows)
target = demo / "CUBE_100_models.zip"
temp = target.with_suffix(".zip.part")
prefix = "Atlas100/"
with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
    def metadata(name, obj):
        z.writestr(prefix + "Evidence/" + name + ".json", json.dumps(obj, ensure_ascii=False, indent=2))
    z.writestr(prefix + "demo/CUBE_Atlas.csv", out.getvalue().encode("utf-8-sig"))
    z.write(demo / "CUBE_100.jpg", prefix + "demo/CUBE_100.jpg")
    metadata("sites", sites)
    metadata("validation", {s["model"]: entries[s["model"]] for s in sites})
    metadata("photo-credits", {k: v for k, v in credits.items() if k in used})
    for site, row in zip(sites, rows[1:]):
        key = site["model"]
        val = entries[key]
        assert val["name"] == row[2] and val["path"] == "demo/" + row[11]
        assert not (val["errors"] or val["warnings"]) and len(val["blocks"]) == 9 and min(val["blocks"]) > 0
        z.write(val["path"], prefix + val["path"])
        record = Path("heritage/data") / (site["shot"] + ".json") if site["kind"] == "mvs" else atlas / "records" / (key + ".json")
        z.write(record, prefix + "Evidence/reconstruction/" + key + ".json")
    notes = (demo / "CUBE.md").read_text().split("## 素材与许可")[-1]
    z.writestr(prefix + "README.md", """# 方寸世界 · 原图鉴 100 处

[预览图](demo/CUBE_100.jpg) 按 [清单](demo/CUBE_Atlas.csv) 从左到右、从上到下排列。清单里的模型路径从 demo 目录起算。每个 GLB 有 9 个可分离的拼块，统一适配魔方面，未保留建筑之间的真实比例。

6 处采用多视角摄影测量，7 处采用激光点云。87 处依据照片推断深度，其中 15 处展示相对地形起伏。遮挡区和背面为估计，不能作为测绘数据。逐项记录见 Evidence/reconstruction。Evidence/sites.json 中的 shot 和 refs 对应 Evidence/photo-credits.json 的图片键。摄影测量数据由 FUNES.WORLD Research Team 提供，具体对象链接见清单。

## 相关数据和许可

""" + notes.split("浮世绘来自")[0].strip() + "\n\n" + "激光点云与正射影像" + notes.split("激光点云与正射影像")[1].split("地图预览来自")[0] + "\n\n推断模型使用" + notes.split("推断模型使用")[1])
with ZipFile(temp) as z:
    assert len([p for p in z.namelist() if p.endswith(".glb")]) == 100
    assert len([p for p in z.namelist() if "/reconstruction/" in p]) == 100
    assert z.testzip() is None
temp.replace(target)
print("Verified", target, target.stat().st_size)
