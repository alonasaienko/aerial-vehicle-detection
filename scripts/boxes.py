import unittest
import tempfile
from pathlib import Path
import numpy as np
import cv2

def square(box):
    return (box[2] - box[0]) * (box[3] - box[1])

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])

    if w <=0 or h <=0:
        return 0.0

    intersect = h * w
    union = square(a) + square(b) - intersect

    return intersect/union

def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    y1 = cy - h/2
    y2 = cy + h/2
    x1 = cx - w/2
    x2 = cx + w/2

    x1 = x1 * img_w
    y1 = y1 * img_h
    x2 = x2 * img_w
    y2 = y2 * img_h

    return (x1, y1, x2, y2)

def read_yolo(path, img_w, img_h):
    if path.exists():
        lines = path.read_text().splitlines()
        boxes = []
        for line in lines:
            values = [float(v) for v in line.split()]
            conf = values[5] if len(values) == 6 else 1.0
            box = yolo_to_xyxy(values[1], values[2], values[3], values[4], img_w=img_w, img_h=img_h)
            boxes.append((*box, conf))
        return boxes
    else:
        return []

def write_yolo(path, boxes, img_w, img_h):
    lines = []
    for x1, y1, x2, y2, conf in boxes:
        cx, cy, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h)
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {conf:.4f}")
    path.write_text("\n".join(lines))
    
def tile_starts(length, size=640, overlap=0.2):
    coordinates = []
    start = 0
    step = int(size * (1 - overlap))
    if length <= size:
        return [0]
    while start+size < length:
        coordinates.append(start)
        start+= step
    if coordinates[-1] != length-size:
        coordinates.append(length-size)
    return coordinates

def nms(boxes, iou_thr=0.5):
    unique_boxes = []
    sorted_boxes = sorted(boxes, key=lambda x: x[-1], reverse=True)
    for box in sorted_boxes:
        if all(iou(box, k) < iou_thr for k in unique_boxes):
            unique_boxes.append(box)
    return unique_boxes

def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return (cx, cy, bw, bh)


def match(boxes_a, boxes_b, iou_thr=0.3):
    candidates = []
    for i, a in enumerate(boxes_a):
        for j, b in enumerate(boxes_b):
            v = iou(a, b)
            if v >= iou_thr:
                candidates.append((v, i, j))
    pairs = []
    sorted_candidates = sorted(candidates, key=lambda x: x[0], reverse=True)
    used_a = set()
    used_b = set()
    for v, i, j in sorted_candidates:
        if i not in used_a and j not in used_b:
            pairs.append((boxes_a[i], boxes_b[j]))
            used_a.add(i)
            used_b.add(j)
    only_a = []
    for i, a in enumerate(boxes_a):
        if i not in used_a:
            only_a.append(a)

    only_b = []
    for j, b in enumerate(boxes_b):
        if j not in used_b:
            only_b.append(b)
    return pairs, only_a, only_b

def center_match(boxes_a, boxes_b, max_rel=1.5):
    candidates = []
    for i, a in enumerate(boxes_a):
        aw, ah = a[2] - a[0], a[3] - a[1]
        acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
        diag = (aw ** 2 + ah ** 2) ** 0.5
        for j, b in enumerate(boxes_b):
            bw = b[2] - b[0]
            d = (((b[0] + b[2]) / 2 - acx) ** 2 + ((b[1] + b[3]) / 2 - acy) ** 2) ** 0.5
            if d <= max_rel * diag and 0.5 <= bw / aw <= 2:
                candidates.append((d, i, j))
    used_a, used_b, pairs = set(), set(), []
    for d, i, j in sorted(candidates):
        if i not in used_a and j not in used_b:
            pairs.append((i, j))
            used_a.add(i)
            used_b.add(j)
    return pairs


def track(frames, max_rel=1.5, max_gap=3):
    last = {}  
    next_id = 0
    result = []
    for t, boxes in enumerate(frames):
        active = [(tid, box) for tid, (ft, box) in last.items() if t - ft <= max_gap]
        ids = [None] * len(boxes)
        for i, j in center_match([box for _, box in active], boxes, max_rel):
            ids[j] = active[i][0]
        for j, box in enumerate(boxes):
            if ids[j] is None:
                ids[j] = next_id
                next_id += 1
            last[ids[j]] = (t, box)
        result.append(ids)
    return result


def drop_contained(boxes, thr=0.8):
    kept = []
    for i, a in enumerate(boxes):
        inside = False
        for j, b in enumerate(boxes):
            if j == i or square(b) <= square(a):
                continue
            w = min(a[2], b[2]) - max(a[0], b[0])
            h = min(a[3], b[3]) - max(a[1], b[1])
            if w > 0 and h > 0 and w * h >= thr * square(a):
                inside = True
                break
        if not inside:
            kept.append(a)
    return kept


class TestBoxes(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)          
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 1/3)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)    
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0)

    def test_yolo_to_xyxy(self):
        self.assertEqual(yolo_to_xyxy(0.5, 0.5, 0.2, 0.4, 100, 50), (40, 15, 60, 35))

    def test_read_yolo(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "001.txt"
            p.write_text("0 0.5 0.5 0.2 0.4 0.87\n0 0.1 0.1 0.1 0.1\n")
            boxes = read_yolo(p, 100, 50)
            self.assertEqual(len(boxes), 2)
            self.assertEqual(boxes[0], (40, 15, 60, 35, 0.87))
            self.assertEqual(boxes[1][4], 1.0)                      
            self.assertEqual(read_yolo(Path(d) / "nope.txt", 100, 50), [])  

    def test_tile_starts(self):
        self.assertEqual(tile_starts(640), [0])
        self.assertEqual(tile_starts(500), [0])
        self.assertEqual(tile_starts(1920), [0, 512, 1024, 1280])
        self.assertEqual(tile_starts(3840), [0, 512, 1024, 1536, 2048, 2560, 3072, 3200])

    def test_nms(self):
        a = (0, 0, 10, 10, 0.9)
        b = (1, 0, 11, 10, 0.8)   
        c = (20, 20, 30, 30, 0.7)  
        self.assertEqual(nms([]), [])
        self.assertEqual(nms([a, b, c]), [a, c])
        self.assertEqual(nms([b, a]), [a])       
        self.assertEqual(nms([a, c, b]), [a, c])

    def test_xyxy_to_yolo(self):
        self.assertEqual(xyxy_to_yolo(40, 15, 60, 35, 100, 50), (0.5, 0.5, 0.2, 0.4))

    def test_match(self):
        a1, a2 = (0, 0, 10, 10, 0.9), (50, 50, 60, 60, 0.8)
        b1, b3 = (1, 0, 11, 10, 0.7), (100, 100, 110, 110, 0.6)
        pairs, only_a, only_b = match([a1, a2], [b1, b3])
        self.assertEqual(pairs, [(a1, b1)])
        self.assertEqual(only_a, [a2])
        self.assertEqual(only_b, [b3])
        self.assertEqual(match([], [b1]), ([], [], [b1]))

    def test_write_yolo(self):
        boxes = [(40, 15, 60, 35, 0.87), (0, 0, 10, 10, 0.5)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.txt"
            write_yolo(p, boxes, 100, 50)
            back = read_yolo(p, 100, 50)
        self.assertEqual(len(back), 2)
        for got, want in zip(back, boxes):
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, places=3) 

    def test_track(self):
        car = (0, 0, 10, 10, 0.9)
        car_moved = (8, 0, 18, 10, 0.9)
        other = (50, 50, 60, 60, 0.8)
        frames = [[car], [car_moved, other], [other], [], [], [other]]
        self.assertEqual(track(frames), [[0], [0, 1], [1], [], [], [1]])
        self.assertEqual(track([[other], [], [], [], [other]]), [[0], [], [], [], [1]])

    def test_drop_contained(self):
        car = (0, 0, 100, 200, 0.6)
        half = (50, 0, 100, 200, 0.9)        
        other = (90, 150, 140, 260, 0.5)     
        self.assertEqual(drop_contained([half, car, other]), [car, other])
        self.assertEqual(drop_contained([]), [])
