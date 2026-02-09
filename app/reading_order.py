"""
Reading order determination for classical CJK vertical texts.

Implements the XY-Cut algorithm (as used by NDL Koten OCR) with
graph-based smoothing for optimal reading order of detected text regions.

Classical texts read: top-to-bottom within columns, right-to-left across columns.
"""

import math
import numpy as np
from dataclasses import dataclass


@dataclass
class TextBox:
    """A detected text region with bounding box."""
    x1: int
    y1: int
    x2: int
    y2: int
    text: str = ""
    confidence: float = 0.0
    order: int = -1

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2

    @property
    def cy(self):
        return (self.y1 + self.y2) / 2

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return self.width * self.height

    @property
    def is_vertical(self):
        return self.height > self.width


def compute_iou(a: TextBox, b: TextBox) -> float:
    """Compute Intersection over Union of two boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)

    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    union = a.area + b.area - inter
    if union <= 0:
        return 0.0
    return inter / union


def compute_intersection_over_min(a: TextBox, b: TextBox) -> float:
    """Compute intersection / min_area (NDL approach for duplicate detection)."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)

    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    min_area = min(a.area, b.area)
    if min_area <= 0:
        return 0.0
    return inter / min_area


def remove_duplicate_boxes(boxes: list[TextBox],
                           iom_threshold: float = 0.8,
                           iou_threshold: float = 0.4) -> list[TextBox]:
    """
    Remove overlapping duplicate detections (NDL approach).

    Keep the larger box when two boxes significantly overlap.
    Uses two criteria:
    - intersection / min_area > iom_threshold
    - intersection / union > iou_threshold
    """
    if len(boxes) <= 1:
        return boxes

    # Sort by area descending (keep larger boxes)
    sorted_boxes = sorted(boxes, key=lambda b: b.area, reverse=True)
    keep = []

    for box in sorted_boxes:
        is_duplicate = False
        for kept in keep:
            iom = compute_intersection_over_min(box, kept)
            iou = compute_iou(box, kept)
            if iom > iom_threshold or iou > iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            keep.append(box)

    return keep


def determine_orientation(boxes: list[TextBox]) -> str:
    """
    Determine if the document is vertical or horizontal text.

    Based on NDL approach: count vertical vs horizontal lines.
    """
    if not boxes:
        return "vertical"

    n_vertical = sum(1 for b in boxes if b.is_vertical)
    n_horizontal = len(boxes) - n_vertical

    # If fewer total lines than 2x vertical lines, it's vertical
    if len(boxes) < n_vertical * 2:
        return "vertical"
    if n_vertical > n_horizontal:
        return "vertical"
    return "horizontal"


def xy_cut_order(boxes: list[TextBox], orientation: str = "vertical") -> list[TextBox]:
    """
    Determine reading order using recursive XY-Cut algorithm.

    This is the core algorithm from NDL Koten OCR:
    1. Compute projection profiles over the bounding box grid
    2. Find the largest gap (split axis)
    3. Recursively split and order sub-groups
    4. For vertical text: within each group, sort right-to-left then top-to-bottom

    Args:
        boxes: List of TextBox objects
        orientation: "vertical" or "horizontal"

    Returns:
        boxes with .order field set
    """
    if not boxes:
        return boxes

    ordered = _xy_cut_recursive(boxes, orientation)

    for i, box in enumerate(ordered):
        box.order = i

    return ordered


def _xy_cut_recursive(boxes: list[TextBox], orientation: str,
                       depth: int = 0, max_depth: int = 50) -> list[TextBox]:
    """Recursive XY-Cut implementation."""
    if len(boxes) <= 1 or depth >= max_depth:
        return boxes

    # Get bounding rectangle of all boxes
    all_x1 = min(b.x1 for b in boxes)
    all_y1 = min(b.y1 for b in boxes)
    all_x2 = max(b.x2 for b in boxes)
    all_y2 = max(b.y2 for b in boxes)

    total_w = all_x2 - all_x1
    total_h = all_y2 - all_y1

    if total_w <= 0 or total_h <= 0:
        return boxes

    # Resolution for projection histogram
    resolution = 100

    # Try horizontal split (split along Y axis)
    h_gap, h_pos = _find_largest_gap(boxes, 'y', all_y1, all_y2, resolution)

    # Try vertical split (split along X axis)
    v_gap, v_pos = _find_largest_gap(boxes, 'x', all_x1, all_x2, resolution)

    # Normalize gaps relative to dimensions
    h_gap_norm = h_gap / total_h if total_h > 0 else 0
    v_gap_norm = v_gap / total_w if total_w > 0 else 0

    min_gap = 0.01  # Minimum gap threshold (1%)

    # Decide split direction
    if h_gap_norm < min_gap and v_gap_norm < min_gap:
        # No significant gap - leaf node
        return _sort_leaf(boxes, orientation)

    if v_gap_norm >= h_gap_norm:
        # Split vertically (left/right groups)
        left = [b for b in boxes if b.cx < v_pos]
        right = [b for b in boxes if b.cx >= v_pos]

        if not left or not right:
            return _sort_leaf(boxes, orientation)

        left_ordered = _xy_cut_recursive(left, orientation, depth + 1, max_depth)
        right_ordered = _xy_cut_recursive(right, orientation, depth + 1, max_depth)

        if orientation == "vertical":
            # Right-to-left for vertical text
            return right_ordered + left_ordered
        else:
            # Left-to-right for horizontal text
            return left_ordered + right_ordered
    else:
        # Split horizontally (top/bottom groups)
        top = [b for b in boxes if b.cy < h_pos]
        bottom = [b for b in boxes if b.cy >= h_pos]

        if not top or not bottom:
            return _sort_leaf(boxes, orientation)

        top_ordered = _xy_cut_recursive(top, orientation, depth + 1, max_depth)
        bottom_ordered = _xy_cut_recursive(bottom, orientation, depth + 1, max_depth)

        # Top to bottom always
        return top_ordered + bottom_ordered


def _find_largest_gap(boxes: list[TextBox], axis: str,
                       range_min: float, range_max: float,
                       resolution: int = 100) -> tuple[float, float]:
    """
    Find the largest gap in the projection profile along given axis.

    Returns (gap_size, gap_center_position).
    """
    total_range = range_max - range_min
    if total_range <= 0:
        return 0.0, range_min

    bin_size = total_range / resolution
    histogram = np.zeros(resolution, dtype=np.int32)

    for box in boxes:
        if axis == 'x':
            start = box.x1
            end = box.x2
        else:
            start = box.y1
            end = box.y2

        bin_start = max(0, int((start - range_min) / bin_size))
        bin_end = min(resolution, int((end - range_min) / bin_size) + 1)

        for i in range(bin_start, bin_end):
            histogram[i] += 1

    # Find largest gap (longest run of zeros)
    max_gap_start = -1
    max_gap_len = 0
    current_start = -1
    current_len = 0

    for i in range(resolution):
        if histogram[i] == 0:
            if current_start == -1:
                current_start = i
                current_len = 1
            else:
                current_len += 1
        else:
            if current_len > max_gap_len:
                max_gap_len = current_len
                max_gap_start = current_start
            current_start = -1
            current_len = 0

    if current_len > max_gap_len:
        max_gap_len = current_len
        max_gap_start = current_start

    if max_gap_start == -1:
        return 0.0, range_min

    gap_size = max_gap_len * bin_size
    gap_center = range_min + (max_gap_start + max_gap_len / 2) * bin_size

    return gap_size, gap_center


def _sort_leaf(boxes: list[TextBox], orientation: str) -> list[TextBox]:
    """Sort boxes within a leaf node of the XY-Cut tree."""
    if orientation == "vertical":
        # For vertical text: sort by x descending (right-to-left),
        # then by y ascending (top-to-bottom) within same column
        return sorted(boxes, key=lambda b: (-b.cx, b.cy))
    else:
        # For horizontal text: sort by y ascending (top-to-bottom),
        # then by x ascending (left-to-right)
        return sorted(boxes, key=lambda b: (b.cy, b.cx))


def smooth_reading_order(boxes: list[TextBox]) -> list[TextBox]:
    """
    Smooth reading order using minimum-distance path optimization.

    Based on NDL's graph-based approach: find a path through all boxes
    that minimizes total spatial distance while respecting the initial order.
    """
    if len(boxes) <= 2:
        return boxes

    n = len(boxes)

    # Calculate page diagonal for normalization
    all_x1 = min(b.x1 for b in boxes)
    all_y1 = min(b.y1 for b in boxes)
    all_x2 = max(b.x2 for b in boxes)
    all_y2 = max(b.y2 for b in boxes)
    diag = math.sqrt((all_x2 - all_x1) ** 2 + (all_y2 - all_y1) ** 2)
    if diag <= 0:
        return boxes

    # Greedy nearest-neighbor with order penalty
    order_range = max(1, max(b.order for b in boxes) - min(b.order for b in boxes))
    used = [False] * n
    result = []

    # Start from the box with order=0
    start_idx = min(range(n), key=lambda i: boxes[i].order)
    used[start_idx] = True
    result.append(boxes[start_idx])

    for _ in range(n - 1):
        last = result[-1]
        best_idx = -1
        best_cost = float('inf')

        for j in range(n):
            if used[j]:
                continue

            # Spatial distance
            dist = math.sqrt((last.cx - boxes[j].cx) ** 2 +
                             (last.cy - boxes[j].cy) ** 2)
            dist_norm = dist / diag

            # Order deviation penalty
            expected_order = last.order + 1
            order_dev = abs(boxes[j].order - expected_order) / order_range

            # Combined cost (spatial distance + mild order penalty)
            cost = dist_norm + 0.3 * order_dev

            if cost < best_cost:
                best_cost = cost
                best_idx = j

        if best_idx >= 0:
            used[best_idx] = True
            result.append(boxes[best_idx])

    # Re-assign order
    for i, box in enumerate(result):
        box.order = i

    return result
