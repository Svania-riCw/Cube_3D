"""Build seven textured, sliced Shanghai dioramas from OpenStreetMap XML.
Usage: python continuum/atlas/shanghai.py /tmp
Inputs st-{campus,pudong,palace,bund}.osm, from the OSM map API (see BOUNDS).
Requires numpy, Pillow, shapely and mapbox-earcut.
"""

import io
import json
import math
import random
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mapbox_earcut
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, LineString, Point, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

BOUNDS = dict(
    campus=(121.581, 31.169, 121.603, 31.188),
    pudong=(121.490, 31.229, 121.508, 31.247),
    bund=(121.484, 31.232, 121.494, 31.244),
    palace=(121.486, 31.179, 121.500, 31.192),
)
SCENES = [
    ("Pearl", "东方明珠", "Oriental Pearl Tower", "pudong", 121.495167, 31.241938, 610),
    ("ShanghaiTower", "上海中心大厦", "Shanghai Tower", "pudong", 121.501267, 31.235619, 780),
    ("Jinmao", "金茂大厦", "Jin Mao Tower", "pudong", 121.501420, 31.237250, 540),
    (
        "SWFC",
        "上海环球金融中心",
        "Shanghai World Financial Center",
        "pudong",
        121.503041,
        31.236577,
        625,
    ),
    ("ChinaArt", "中华艺术宫", "China Art Museum", "palace", 121.489926, 31.186484, 350),
    ("Waitan", "外滩万国建筑群", "The Bund", "bund", 121.48588, 31.23850, 625),
    ("ShanghaiTech", "上海科技大学", "ShanghaiTech University", "campus", 121.59029, 31.17928, 1180),
]
CREDIT = "Map data © OpenStreetMap contributors, ODbL 1.0 · https://www.openstreetmap.org/copyright"
COLORS = [
    "#345462",
    "#56a5b1",
    "#99bd83",
    "#52875d",
    "#ffefd1",
    "#b54735",
    "#8eb5ba",
    "#2d536a",
    "#bbd8dc",
    "#b29977",
    "#b35c42",
    "#edcf90",
    "#78858c",
    "#e6d6b9",
    "#628245",
    "#dae0d9",
    "#599166",
    "#386e55",
    "#ffcd73",
    "#903549",
    "#df6981",
    "#392d32",
    "#d3a693",
    "#7e99a6",
    "#71848a",
    "#f9f6e3",
    "#a83c28",
    "#cc3926",
    "#ef5841",
    "#ebc57b",
    "#75aeba",
    "#4d8193",
]


def texture():
    im = Image.new("RGB", (1024, 1024))
    d = ImageDraw.Draw(im)
    for i, c in enumerate(COLORS):
        x, y = i % 8 * 128, i // 8 * 128
        d.rectangle((x, y, x + 127, y + 127), c)
    for k, wall in enumerate(
        ["#d3aa88", "#bb6749", "#8fb7c3", "#f6e5c7", "#5291a9", "#9cb7c3", "#f6f2dc", "#ca906d"]
    ):
        x = 128 * k
        d.rectangle((x, 512, x + 127, 1023), wall)
        for j in range(20):
            for i in range(10):
                a, b = x + i * 12 + 4, 515 + j * 25
                glass = random.choice(["#28536b", "#426979", "#496c7e", "#527c90", "#7392a0", "#f4cf89"])
                d.rectangle(
                    (a, b, a + (10 if k in (2, 4, 5) else 8), b + (21 if k in (2, 4, 5) else 16)), glass
                )
                d.line((a, b + 1, a + 8, b + 1), "#344d5f")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=96, subsampling=0)
    return buf.getvalue()


def flat(c):
    return ((c % 8 + 0.5) / 8, (c // 8 + 0.5) / 8)


def pieces(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from pieces(g)


def polygon(points, material):
    if len(points) < 3:
        return
    uv = [flat(material)] * len(points) if isinstance(material, int) else material
    vertices = [(*pt, *t) for pt, t in zip(points, uv)]

    # Clip at tile boundaries with linear interpolation of the texture coordinates.
    def split(poly, axis, limit):
        left, right = [], []
        for a, b in zip(poly[-1:] + poly[:-1], poly):
            if (a[axis] - limit) * (b[axis] - limit) < 0:
                t = (limit - a[axis]) / (b[axis] - a[axis])
                p = tuple(v + t * (w - v) for v, w in zip(a, b))
                left.append(p)
                right.append(p)
            if b[axis] <= limit:
                left.append(b)
            if b[axis] >= limit:
                right.append(b)
        return left, right

    def emit(poly, axis, index):
        if len(poly) < 3:
            return
        if axis == 2:
            for i in range(1, len(poly) - 1):
                tiles[index].append((poly[0], poly[i], poly[i + 1]))
            return
        vals = [v[axis] for v in poly]
        low, high = min(vals), max(vals)
        if high < -half or low > half:
            return
        if low < -half:
            poly = split(poly, axis, -half)[1]
        if high > half:
            poly = split(poly, axis, half)[0]
        for i, limit in enumerate((-half / 3, half / 3, half)):
            if low > limit:
                continue
            chunk, poly = split(poly, axis, limit) if high > limit else (poly, [])
            emit(chunk, axis + 1, index + (i if axis == 0 else 3 * (2 - i)))
            if not poly:
                break

    emit(vertices, 0, 0)


def surface(poly, z, c):
    rings = [list(r.coords)[:-1] for r in [poly.exterior, *poly.interiors]]
    v = np.array(sum(rings, []), dtype="float64")
    ends = np.cumsum(list(map(len, rings))).astype("uint32")
    for tri in mapbox_earcut.triangulate_float64(v, ends).reshape(-1, 3):
        polygon([(v[i, 0], v[i, 1], z) for i in tri], c)


def block(poly, z, h, wall, roof=None):
    for shape in pieces(poly):
        if shape.area < 0.05:
            continue
        shape = orient(shape, 1)
        surface(shape, z + h, wall if roof is None else roof)
        if not h:
            continue
        for ring in [shape.exterior, *shape.interiors]:
            for a, b in zip(ring.coords, list(ring.coords)[1:]):
                mat = wall
                if wall >= 32:
                    x = (wall - 32) / 8 + 0.004
                    u = x + min(120, max(10, round(math.dist(a, b) / 3.1) * 12)) / 1024
                    v = 0.504 + min(500, max(22, round(h / 3.7) * 25)) / 1024
                    mat = [(x, v), (u, v), (u, 0.504), (x, 0.504)]
                polygon([(*a, z), (*b, z), (*b, z + h), (*a, z + h)], mat)


def ring(x, y, z, r, n=24, phase=0, k=1):
    return [
        (x + r * math.cos(a + phase), y + k * r * math.sin(a + phase), z)
        for a in (i * math.tau / n for i in range(n))
    ]


def band(a, b, c):
    for i in range(len(a)):
        polygon([a[i - 1], a[i], b[i], b[i - 1]], c[i % len(c)] if isinstance(c, list) else c)


def tower(x, y, kind):
    def tube(z, h, r, c, n=24):
        a, b = ring(x, y, z, r, n), ring(x, y, z + h, r, n)
        band(a, b, c)
        polygon(b, c)

    if kind == "Pearl":
        for i in range(3):
            a = i * math.tau / 3

            def column(r, z):
                return ring(x + r * math.cos(a), y + r * math.sin(a), z, 5.7, 12)

            band(column(64, 0), column(13, 104), 15)
            band(column(13, 0), column(13, 289), [4, 15, 23, 15])
        tube(264, 158, 7, 15)
        tube(416, 52, 2, 5)
        for j, (z, r) in enumerate(
            [(94, 40), (267, 28), (350, 10), (142, 7), (171, 7), (200, 7), (229, 7)]
        ):
            for k in range(16):

                def latitude(i):
                    a = math.pi * (i / 16 - 0.5)
                    return ring(x, y, z + r * math.sin(a), r * math.cos(a), 32)

                band(latitude(k), latitude(k + 1), [19, 20, 19, 5] if k not in (6, 9) else 8)
        for z, r in [(77, 38), (99, 40), (259, 29), (276, 28), (351, 11)]:
            tube(z, 3, r, 8)
    elif kind == "ShanghaiTower":

        def level(z):
            u = z / 632
            pts = []
            for i in range(42):
                a = i * math.tau / 42
                r = (61 - 24 * u) * (1 + 0.109 * math.cos(3 * a))
                pts.append((x + r * math.cos(a + 2.1 * u), y + r * math.sin(a + 2.1 * u), z))
            return pts

        for i in range(128):
            z = i * 632 / 128
            band(level(z), level(z + 4.2), [7, 31, 30, 31, 6, 31, 7])
            band(level(z + 4.2), level((i + 1) * 632 / 128), 8 if i % 14 else 18)
        polygon(level(632), 7)
    elif kind == "Jinmao":
        z = 0
        for j, h in enumerate([68, 54, 46, 40, 35, 29, 26, 22, 19, 16, 13, 11, 9, 7]):
            r = 44 - 2.34 * j
            band(ring(x, y, z, r, 8), ring(x, y, z + h, r, 8), [6, 7, 23, 31])
            for i in range(8):
                a = i * math.pi / 4
                band(
                    ring(x + r * math.cos(a), y + r * math.sin(a), z, 2.3, 4),
                    ring(x + r * math.cos(a), y + r * math.sin(a), z + h, 2.3, 4),
                    15,
                )
            z += h
            tube(z - 3, 3, r + 2, 8, 8)
        tube(z, 420.5 - z, 3, 15)
    elif kind == "SWFC":

        def floor(z, a=-1, b=1):
            w, d = 43 - z * 0.017, 36 - z * 0.052
            return [(x + w * i, y + d * j, z) for i, j in [(a, -1), (b, -1), (b, 1), (a, 1)]]

        for i in range(101):
            z = i * 492 / 101
            for a, b in [(-1, -0.72), (0.72, 1)] if 89 <= i < 99 else [(-1, 1)]:
                band(floor(z, a, b), floor(z + 4.25, a, b), [31, 6, 7, 23])
                band(floor(z + 4.25, a, b), floor((i + 1) * 492 / 101, a, b), 8)
        polygon(floor(492), 8)
        polygon(floor(89 * 492 / 101), 8)
    elif kind == "ChinaArt":
        block(box(-124, -102, 124, 102), 0, 10, 32, 4)
        for i in [-1, 1]:
            for j in [-1, 1]:
                block(box(i * 31 - 10, j * 31 - 10, i * 31 + 10, j * 31 + 10), 10, 28, 26)
        for i in range(12):
            r = 39 + 3.35 * i
            block(box(-r, -r, r, r), 36 + i * 2.65, 2.65, 26 + i % 3, 28)
            for j in range(-int(r) + 4, int(r), 9):
                for side in [-1, 1]:
                    block(box(j - 2, r * side - 3, j + 2, r * side + 3), 36 + i * 2.65, 2.6, 27)
        block(box(-52, -52, 52, 52), 67.9, 1, 7)


def save(name):
    data = bytearray()
    doc = dict(
        asset=dict(version="2.0", copyright=CREDIT),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[
            dict(
                name=name, children=list(range(1, 10)), rotation=[-math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
            )
        ],
        meshes=[],
        bufferViews=[],
        accessors=[],
        materials=[
            dict(name="Base"),
            dict(
                name="City", pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0)
            ),
        ],
        textures=[dict(source=0)],
    )

    def push(buf):
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(buf)))
        data.extend(buf)
        data.extend(bytes(-len(data) % 4))
        return len(doc["bufferViews"]) - 1

    doc["images"] = [dict(bufferView=push(texture()), mimeType="image/jpeg")]

    def attr(arr, kind):
        index = kind == "SCALAR"
        acc = dict(
            bufferView=push(arr.astype("<u2" if index else "<f4").tobytes()),
            count=len(arr),
            type=kind,
            componentType=5123 if index else 5126,
        )
        if kind == "VEC3":
            acc.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    for i, faces in enumerate(tiles):
        offset = [i % 3 - 1, 1 - i // 3, 0]
        v = np.array(faces)
        v[:, :, :3] = v[:, :, :3] * (1.5 / half) - offset
        normal = np.cross(v[:, 1, :3] - v[:, 0, :3], v[:, 2, :3] - v[:, 0, :3])
        length = np.linalg.norm(normal, axis=1)
        keep = length > 1e-10
        normal = normal[keep] / length[keep, None]
        vertices = np.concatenate([v[keep], np.repeat(normal[:, None, :], 3, axis=1)], axis=2)
        prim = []
        for chunk in np.array_split(vertices, 1 + len(vertices) // 20000):
            values, indices = np.unique(chunk.reshape(-1, 8).round(7), axis=0, return_inverse=True)
            attrs = dict(
                POSITION=attr(values[:, :3], "VEC3"),
                TEXCOORD_0=attr(values[:, 3:5], "VEC2"),
                NORMAL=attr(values[:, 5:], "VEC3"),
            )
            prim.append(dict(attributes=attrs, indices=attr(indices.ravel(), "SCALAR"), material=1))
        doc["meshes"].append(dict(primitives=prim))
        doc["nodes"].append(dict(name=name + "-" + str(i), mesh=i, translation=offset))
    doc["buffers"] = [dict(byteLength=len(data))]
    meta = json.dumps(doc, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    content = (
        struct.pack("<II", len(meta), 0x4E4F534A)
        + meta
        + struct.pack("<II", len(data), 0x004E4942)
        + data
    )
    Path("demo/CUBE_3D", name + ".glb").write_bytes(
        struct.pack("<III", 0x46546C67, 2, len(content) + 12) + content
    )


def scene(key, lon, lat, name):
    def project(n):
        return ((float(n.get("lon")) - lon) * 95270, (float(n.get("lat")) - lat) * 110880)

    root = ET.parse(Path(sys.argv[1], f"st-{key}.osm"))
    xy = {n.get("id"): project(n) for n in root.findall("node")}
    boundary = box(-half, -half, half, half)
    campus = key == "campus"
    block(boundary, -half * 0.032, half * 0.032, 0, 2 if campus else 13)
    buildings = []
    lanes = []
    tracks = []
    water_areas = []
    blocks = []
    for way in root.findall("way"):
        pts = [xy[nd.get("ref")] for nd in way.findall("nd")]
        if len(pts) < 2:
            continue
        line = LineString(pts)
        if not line.intersects(boundary):
            continue
        tags = {t.get("k"): t.get("v") for t in way.findall("tag")}
        label = tags.get("name", "")
        road = tags.get("highway")
        if road and tags.get("tunnel") != "yes":
            size = {
                "path": 1,
                "footway": 1.2,
                "service": 2.8,
                "cycleway": 1.5,
                "steps": 1.6,
                "secondary": 7,
                "primary": 9,
            }.get(road, 4)
            lanes.append((line, size))
        if tags.get("waterway") in ("river", "stream", "canal"):
            water = line.buffer(8 if campus else 24, quad_segs=2)
            block(water, 0.18, 0, 1)
            water_areas.append(water)
        if len(pts) < 4 or pts[0] != pts[-1]:
            continue
        shape = Polygon(pts).buffer(0).intersection(boundary)
        if shape.area < 2:
            continue
        if tags.get("natural") == "water" or tags.get("water"):
            block(shape, 0.17, 0, 1)
            water_areas.append(shape)
        if tags.get("leisure") in ("garden", "park") or tags.get("landuse") in ("grass", "forest"):
            block(shape, 0.11, 0, 16)
        if tags.get("leisure") in ("pitch", "track", "stadium"):
            block(shape, 0.45, 0, 10 if tags.get("leisure") == "track" else 3)
            block(shape.boundary.buffer(0.48), 0.46, 0, 4)
            if tags.get("leisure") == "track" and shape.area > 10000:
                tracks.append(shape)
            blocks.append(shape)
        if "building" not in tags or tags.get("building") == "roof":
            continue
        if key in ("pudong", "palace") and (
            shape.distance(Point(0, 0)) < 22
            or any(
                x in label
                for x in ["上海中心大厦", "东方明珠", "金茂大厦", "上海环球金融中心", "中华艺术宫"]
            )
        ):
            continue
        if key == "palace" and shape.distance(Point(0, 0)) < 115:
            continue
        try:
            floors = int(tags.get("building:levels", 7 if "公寓" in label else 5))
            height = float(tags.get("height", floors * 3.9))
        except ValueError:
            height = 18
        if "图书馆" in label:
            height = 28
        if "体育馆" in label:
            height = 20
        if key == "pudong":
            height = min(112, height)
        if campus and not label and shape.area < 420:
            height = 5
        buildings.append((shape, height, label))
        blocks.append(shape)
    if tracks:
        track = max(tracks, key=lambda g: g.area)
        field = track.buffer(-10, join_style=2)
        block(field, 0.55, 0, 3)
        for i in range(1, 8):
            block(track.buffer(-i * 1.24).boundary.buffer(0.12), 0.57, 0, 4)
        center = field.centroid
        block(center.buffer(9.15).boundary.buffer(0.21), 0.58, 0, 4)
        from shapely.affinity import rotate

        edges = list(field.minimum_rotated_rectangle.exterior.coords)
        a, b = max(zip(edges, edges[1:]), key=lambda pair: math.dist(*pair))
        angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) - 90
        for w, h in [(34, 52), (34, 0.15)]:
            pitch = box(center.x - w, center.y - h, center.x + w, center.y + h)
            block(rotate(pitch, angle).boundary.buffer(0.21), 0.59, 0, 4)
    for line, size in lanes:
        block(
            line.simplify(0.6).buffer(size, quad_segs=2), 0.26 + size * 0.012, 0, 12 if size > 2 else 4
        )
    if key == "bund":
        block(Polygon([(80, -half), (4, half), (half, half), (half, -half)]), 0.36, 0, 1)
    for i, (shape, h, label) in enumerate(buildings):
        # Oblique ambient shadow and recessed rooftop machinery.
        from shapely.affinity import translate

        block(translate(shape, -0.34 * h, 0.27 * h), 0.40 + 0.0001 * i, 0, 14 if campus else 9)
        material = ([32, 33, 35, 39] if campus else [35, 32] if key == "bund" else [34, 36, 37])[
            i % (4 if campus else 2 if key == "bund" else 3)
        ]
        if "体育馆" in label or "图书馆" in label:
            material = 34
        block(shape, 0, h, material, 15 if i % 3 else 13)
        roof = shape.buffer(-1.3, join_style=2)
        block(roof, h, 0.44, 23, 23 if material == 34 else 22 if campus and i % 3 == 1 else 15)
        core = shape.buffer(-7, join_style=2)
        if not core.is_empty:
            block(core, h + 0.44, 1.55, 8, 8 if i % 3 else 12)
        if "图书馆" in label:
            block(shape.buffer(1.2, join_style=2), h * 0.75, 1.6, 4)
            block(shape.buffer(1.2, join_style=2), h - 0.9, 1.1, 4)
    if key in ("pudong", "palace"):
        tower(0, 0, name)
    if key == "bund":
        for j in range(5):
            x = 116 + j * 26
            y = -180 + j * 85
            block(box(x - 4, y - 21, x + 4, y + 21), 0.37, 3, 0, 4)
            block(box(x - 3, y - 12, x + 3, y + 10), 3.37, 3, 4, 5)
        for z, r, h in [(0, 14, 56), (56, 11, 16), (72, 8, 9), (81, 4, 7)]:
            block(box(-32 - r, 5 - r, -32 + r, 5 + r), z, h, 35, 9)
    excluded = unary_union(blocks + water_areas + [l.buffer(r) for l, r in lanes])
    for i in range(1750 if campus else 190):
        x, y = [random.uniform(-half + 6, half - 6) for _ in range(2)]
        if excluded.contains(Point(x, y)) or (key == "bund" and x > 20):
            continue
        if key == "palace" and max(abs(x), abs(y)) < 110:
            continue
        if not campus and x * x + y * y < 3600:
            continue
        r = random.uniform(2.3, 5.3)
        block(Point(x - r * 0.5, y + r * 0.45).buffer(r, quad_segs=2), 0.24, 0, 14)
        band(ring(x, y, 0.5, 0.65, 5), ring(x, y, 5, 0.5, 5), 9)
        a = ring(x, y, 3, r * 0.59, 6)
        b = ring(x, y, 3 + r, r, 6)
        c = ring(x, y, 4 + r * 1.8, r * 0.18, 6)
        band(a, b, 17)
        band(b, c, random.choice([3, 14, 16, 17]))
        polygon(c, 2)
    print(
        name,
        len(buildings),
        "buildings",
        len(lanes),
        "roads",
        sum(map(len, tiles)),
        "triangles",
        flush=True,
    )


if __name__ == "__main__":
    folder = Path(__file__).parent
    catalog = json.loads((folder / "catalog.json").read_text())
    catalog = [s for s in catalog if s["model"] not in {row[0] for row in SCENES}]
    for name, cn, en, key, lon, lat, width in SCENES:
        random.seed(name)
        half = width / 2
        tiles = [[] for _ in range(9)]
        scene(key, lon, lat, name)
        save(name)
        record = dict(
            model=name,
            source=CREDIT,
            bbox=BOUNDS[key],
            extent_m=width,
            center=[lat, lon],
            geometry="OpenStreetMap footprints with estimated heights, facades, vegetation and procedural landmarks",
        )
        (folder / "records" / (name + ".json")).write_text(
            json.dumps(record, ensure_ascii=False, indent=2)
        )
        url = f"https://www.openstreetmap.org/#map=17/{lat}/{lon}"
        catalog.append(
            dict(
                id=len(catalog),
                n=cn,
                en=en,
                c="中国·上海",
                lat=lat,
                lon=lon,
                model=name,
                kind="designed",
                shot=name,
                url=url,
            )
        )
    (folder / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1))
