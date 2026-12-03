import math
import sys

import matplotlib.pyplot as plt

W_CAR = 1.8  
HFOV = 70    

path = sys.argv[1]
img = plt.imread(path)
h, w = img.shape[:2]
x0, y0, x1, y1 = map(int, sys.argv[2:6]) if len(sys.argv) >= 6 else (0, 0, w, h)
f = (w / 2) / math.tan(math.radians(HFOV / 2))

plt.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
plt.title("2 кліки на машину: лівий край, правий край; Enter — кінець")
while True:
    pts = plt.ginput(2, timeout=0)
    if len(pts) < 2:
        break
    (xa, ya), (xb, yb) = pts
    L = math.hypot(xb - xa, yb - ya)
    plt.plot([xa, xb], [ya, yb], "r-")
    plt.draw()
    print(f"y={ya:4.0f}: {L:5.1f} px -> {W_CAR * f / L:4.0f} m")
