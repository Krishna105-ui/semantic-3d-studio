"""Unified indoor+outdoor taxonomy built on top of the 150 ADE20K classes.

ADE20K covers both interiors (wall, floor, bed, ...) and street scenes (road, building, car, ...),
which is why one ADE20K-trained segmenter works on any video. We fold its 150 classes into
20 map classes that are stable enough to vote on in 3D.
"""
import numpy as np

# id, name, RGB colour, is_thing (gets 3D object instances)
CLASSES = [
    (0, "unlabeled", (120, 120, 120), False),
    (1, "wall", (174, 199, 232), False),
    (2, "floor", (152, 223, 138), False),
    (3, "ceiling", (255, 237, 160), False),
    (4, "road", (128, 64, 128), False),
    (5, "sidewalk", (244, 35, 232), False),
    (6, "building", (70, 70, 70), False),
    (7, "sky", (70, 130, 180), False),
    (8, "vegetation", (107, 142, 35), False),
    (9, "terrain", (152, 251, 152), False),
    (10, "water", (0, 105, 148), False),
    (11, "vehicle", (0, 0, 142), True),
    (12, "person", (220, 20, 60), True),
    (13, "animal", (255, 127, 14), True),
    (14, "furniture", (140, 86, 75), True),
    (15, "door/window", (197, 176, 213), False),
    (16, "appliance", (23, 190, 207), True),
    (17, "fixture", (219, 219, 141), True),
    (18, "street furniture", (250, 170, 30), True),
    (19, "object", (247, 182, 210), True),
]
NAMES = [c[1] for c in CLASSES]
PALETTE = np.array([c[2] for c in CLASSES], dtype=np.uint8)
THINGS = [c[0] for c in CLASSES if c[3]]
SKY = NAMES.index("sky")
GROUND = [NAMES.index(n) for n in ("floor", "road", "sidewalk", "terrain")]

# Whole class names (comma separated) from ADE20K-150 and COCO-panoptic-133. COCO "stuff" names such as
# "wall-brick" or "tree-merged" are matched by their part before the first hyphen.
_GROUPS = {
    "wall": "wall",
    "floor": "floor, rug",
    "ceiling": "ceiling",
    "road": "road, dirt track, runway, railroad",
    "sidewalk": "sidewalk, path, pier, step, stairs, stairway, escalator, pavement, platform",
    "building": ("building, house, skyscraper, tower, hovel, hut, booth, grandstand, bridge, awning, canopy, tent, "
                 "stage, roof"),
    "sky": "sky",
    "vegetation": "tree, grass, plant, potted plant, flower, palm",
    "terrain": "earth, mountain, field, sand, hill, rock, land, ground, dirt, gravel, snow, playingfield",
    "water": "water, sea, river, lake, waterfall, swimming pool, fountain",
    "vehicle": "car, bus, truck, van, minibike, motorcycle, bicycle, boat, ship, airplane, train",
    "person": "person",
    "animal": "animal, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe",
    "furniture": ("bed, cabinet, table, dining table, coffee table, pool table, chair, swivel chair, sofa, couch, "
                  "shelf, armchair, seat, desk, wardrobe, chest of drawers, counter, bookcase, bench, countertop, "
                  "kitchen island, ottoman, buffet, stool, cradle, case, bar"),
    "door/window": "door, screen door, windowpane, window, curtain, blind",
    "appliance": ("refrigerator, stove, oven, microwave, toaster, dishwasher, washer, television receiver, tv, "
                  "computer, laptop, monitor, crt screen, screen, arcade machine, hood, fan, conveyer belt"),
    "fixture": ("lamp, light, chandelier, sconce, sink, toilet, bathtub, shower, fireplace, radiator, railing, "
                "bannister, column, base"),
    "street furniture": ("fence, pole, signboard, streetlight, traffic light, trade name, bulletin board, ashcan, "
                         "flag, fire hydrant, stop sign, parking meter"),
}
_LOOKUP = {name.strip(): NAMES.index(g) for g, names in _GROUPS.items() for name in names.split(",")}


def ade_to_group(id2label: dict) -> np.ndarray:
    """Map each segmenter class index (ADE20K or COCO-panoptic label names) to a map class id."""
    out = np.full(len(id2label), NAMES.index("object"), dtype=np.int64)
    for i, label in id2label.items():
        key = label.split(",")[0].strip().lower()
        for k in (key, key.split("-")[0], key.split()[-1]):
            if k in _LOOKUP:
                out[int(i)] = _LOOKUP[k]
                break
    return out


def legend():
    return [{"id": i, "name": n, "color": list(c), "thing": t} for i, n, c, t in CLASSES]


if __name__ == "__main__":  # self-check
    m = ade_to_group({0: "wall", 1: "coffee table", 2: "road, route", 3: "bed ", 4: "pillow", 5: "traffic light",
                      6: "wall-brick", 7: "sky-other-merged", 8: "dirt-merged", 9: "dining table", 10: "potted plant"})
    assert [NAMES[g] for g in m] == ["wall", "furniture", "road", "furniture", "object", "street furniture",
                                     "wall", "sky", "terrain", "furniture", "vegetation"], [NAMES[g] for g in m]
    print("ok")
