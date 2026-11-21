"""Geometry helpers: map pixel boxes onto the patch grid of a vision-language model."""
import numpy as np


def overlap_weights(box, img_w, img_h, grid_w, grid_h):
    """Fraction of each grid cell covered by `box` = (x1, y1, x2, y2) in pixels.

    The image is split into grid_h x grid_w equal cells in original-image coordinates.
    For Qwen2.5-VL, take grid_h and grid_w from the processor's grid after resizing
    (one cell is one 28x28 pixel patch of the resized image).
    Returns an array of shape (grid_h, grid_w) with values in [0, 1].
    """
    x1, y1, x2, y2 = box
    cw, ch = img_w / grid_w, img_h / grid_h
    xs = np.arange(grid_w) * cw
    ys = np.arange(grid_h) * ch
    ox = np.clip(np.minimum(xs + cw, x2) - np.maximum(xs, x1), 0, None) / cw
    oy = np.clip(np.minimum(ys + ch, y2) - np.maximum(ys, y1), 0, None) / ch
    return np.outer(oy, ox)


def effective_cells(box, img_w, img_h, grid_w, grid_h):
    """How many full cells the box covers; used to decide which items are analyzable."""
    return float(overlap_weights(box, img_w, img_h, grid_w, grid_h).sum())


def area_fraction(box, img_w, img_h):
    x1, y1, x2, y2 = box
    return max(0.0, (x2 - x1) * (y2 - y1)) / (img_w * img_h)


def point_in_box(x, y, box):
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2
