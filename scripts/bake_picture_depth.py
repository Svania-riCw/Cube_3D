"""Bake content-addressed acceleration maps for undegraded reconstructed faces."""
import argparse
import sys
from pathlib import Path
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from picture_relief import CACHE, height_field, key, predict_depth
from picture_cube_solver import load_face_set

parser = argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=CACHE)
args=parser.parse_args()
args.output.mkdir(exist_ok=True,parents=True)
for dataset, size in [('edo',1152), ('art',576), ('photo',576)]:
    faces = load_face_set(str(CACHE.parent/dataset),size)
    for (f, rgb), depth in zip(faces.items(), predict_depth(list(faces.values()))):
        path = args.output / (key(rgb)+'.png')
        assert cv2.imwrite(str(path),height_field(rgb,depth))
        print(dataset,f,path.name,flush=True)
