"""Image interventions for the anchor-occlusion experiment (with controls)."""
import numpy as np
from PIL import Image, ImageFilter


def _clip_box(box, size):
    x1, y1, x2, y2 = box
    w, h = size
    return max(0, int(x1)), max(0, int(y1)), min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))


def background_color(img, box, margin=6):
    """Median colour of a ring just outside the box (estimate of the local background)."""
    arr = np.asarray(img.convert("RGB"))
    x1, y1, x2, y2 = _clip_box(box, img.size)
    X1, Y1 = max(0, x1 - margin), max(0, y1 - margin)
    X2, Y2 = min(arr.shape[1], x2 + margin), min(arr.shape[0], y2 + margin)
    ring = np.ones((Y2 - Y1, X2 - X1), bool)
    ring[(y1 - Y1):(y2 - Y1), (x1 - X1):(x2 - X1)] = False
    return tuple(int(v) for v in np.median(arr[Y1:Y2, X1:X2][ring], axis=0))


def cover_box(img, box, mode="fill", margin=6, blur_radius=8):
    """Return a copy of `img` with `box` covered: 'fill' (background colour) or 'blur'."""
    out = img.convert("RGB").copy()
    x1, y1, x2, y2 = _clip_box(box, out.size)
    if mode == "fill":
        out.paste(background_color(out, box, margin), (x1, y1, x2, y2))
    elif mode == "blur":
        region = out.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(blur_radius))
        out.paste(region, (x1, y1))
    else:
        raise ValueError(mode)
    return out


def _overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def random_same_size_box(box, img_size, avoid=(), seed=13, tries=500):
    """Control region: same size as `box`, placed at random, overlapping none of `avoid`."""
    rng = np.random.default_rng(seed)
    w, h = box[2] - box[0], box[3] - box[1]
    W, H = img_size
    if w >= W or h >= H:
        return None
    for _ in range(tries):
        x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
        cand = (x, y, x + w, y + h)
        if not any(_overlap(cand, a) for a in avoid):
            return cand
    return None
