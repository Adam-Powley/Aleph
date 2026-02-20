import numpy as np
import antropy as ant


xx, yy = np.mgrid[:6, :6]
circle = (xx - 1) ** 2 + (yy - 1) ** 2
box = ((xx < 2) & (yy < 2)).astype(np.int32)
print(box)
