import unittest
import tempfile
from pathlib import Path
import numpy as np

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

class TestBoxes(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)          # однакові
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
        b = (1, 0, 11, 10, 0.8)    # майже як a: IoU = 90/110 ≈ 0.82 → дублікат
        c = (20, 20, 30, 30, 0.7)  # окрема машина
        self.assertEqual(nms([]), [])
        self.assertEqual(nms([a, b, c]), [a, c])
        self.assertEqual(nms([b, a]), [a])        # порядок на вході не важливий
        self.assertEqual(nms([a, c, b]), [a, c])

    def test_xyxy_to_yolo(self):
        self.assertEqual(xyxy_to_yolo(40, 15, 60, 35, 100, 50), (0.5, 0.5, 0.2, 0.4)) 