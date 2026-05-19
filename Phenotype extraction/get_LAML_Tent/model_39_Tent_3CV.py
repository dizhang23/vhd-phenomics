from __future__ import absolute_import, print_function

import os
import csv
import nibabel as nib
import numpy as np
import cv2
from scipy.spatial.distance import pdist, squareform


def calculate_angle(p1, p2, p3):
    """
    Compute three angles of a triangle formed by three points.
    """
    p1, p2, p3 = np.array(p1), np.array(p2), np.array(p3)

    def angle_between(vA, vB):
        norm_A = np.linalg.norm(vA)
        norm_B = np.linalg.norm(vB)
        cos_val = np.dot(vA, vB) / (norm_A * norm_B)
        cos_val = np.clip(cos_val, -1.0, 1.0)
        return np.degrees(np.arccos(cos_val))

    v1 = p1 - p2
    v2 = p3 - p2
    v3 = p2 - p1
    v4 = p3 - p1
    v5 = p1 - p3
    v6 = p2 - p3

    angle2 = angle_between(v3, v4)  # at p1
    angle1 = angle_between(v1, v2)  # at p2
    angle3 = angle_between(v5, v6)  # at p3

    return angle2, angle1, angle3


def calculate_area(label, pixel_spacing):
    """Compute area in mm^2."""
    num_pixels = np.sum(label)
    return num_pixels * pixel_spacing[0] * pixel_spacing[1]


def point_to_line_distance(point, line_start, line_end):
    """Compute distance from a point to a line."""
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end
    return abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1) / (
        np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2) + 1e-8
    )


def get_MAD(label1, label2, pixel_spacing, pid):
    """
    Compute geometric descriptors:
    MAD, angles, area, and max height deviation.
    """

    contours1, _ = cv2.findContours(label1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours2, _ = cv2.findContours(label2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    def max_contour(contours):
        areas = [cv2.contourArea(c) for c in contours]
        return contours[np.argmax(areas)]

    try:
        c1 = max_contour(contours1).reshape(-1, 2)
        c2 = max_contour(contours2).reshape(-1, 2)
    except Exception:
        print(f"[{pid}] No valid contours found.")
        return None, None, None, None

    # Build boundary candidate points
    distance_img = np.zeros_like(label1)

    for p1 in c1:
        for p2 in c2:
            if np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) == 1:
                distance_img[p1[1], p1[0]] = 255

    coords = np.column_stack(np.where(distance_img == 255))

    if len(coords) < 2:
        print(f"[{pid}] Not enough boundary points.")
        return None, None, None, None

    distances = squareform(pdist(coords))
    i, j = np.unravel_index(np.argmax(distances), distances.shape)

    try:
        point1, point2 = coords[i], coords[j]
    except Exception:
        print(f"[{pid}] Cannot extract extreme points.")
        return None, None, None, None

    MAD = np.linalg.norm(point1 - point2) * pixel_spacing[0]

    # max height deviation
    distances_to_line = [point_to_line_distance(pt, point1, point2) for pt in c1]
    idx3 = np.argmax(distances_to_line)
    point3 = c1[idx3]
    MVTH = distances_to_line[idx3] * pixel_spacing[0]

    # area
    area = calculate_area(label1, pixel_spacing)

    # angles
    angles = calculate_angle(point1, point2, point3)

    return MAD, angles, area, MVTH


def extract_id(filename, prefix_len=5, suffix_len=7):
    """Extract patient index from filename."""
    return filename[:-suffix_len][prefix_len:]


if __name__ == "__main__":

    # =========================
    # Configurable paths
    # =========================
    input_folder = "/path/to/nifti_folder"
    output_csv = "/path/to/output.csv"
    id_txt_path = "/path/to/id_list.txt"

    label1_value = 1
    label2_value = 2

    min_area_threshold = 5

    # =========================
    # Load ID list
    # =========================
    with open(id_txt_path, "r") as f:
        id_list = [line.strip() for line in f]

    nii_files = [f for f in os.listdir(input_folder) if f.endswith(".nii.gz")]

    # =========================
    # Write CSV
    # =========================
    with open(output_csv, "w", newline="") as csvfile:
        fieldnames = ["pid", "3ch_MADMS", "Alpha", "Beta", "Theta", "AMVT", "HMVT"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for nii_file in nii_files:

            nii_path = os.path.join(input_folder, nii_file)
            filename_id = extract_id(nii_file)
            pid = id_list[int(filename_id) - 1]

            print(f"Processing {pid}")

            nii_img = nib.load(nii_path)
            data = nii_img.get_fdata()
            spacing = nii_img.header.get_zooms()[:2]

            seg1 = (data == label1_value).astype(np.uint8)
            seg2 = (data == label2_value).astype(np.uint8)

            if np.sum(seg1) < min_area_threshold:
                continue

            mad_ms, angles, area, mvth = get_MAD(seg1, seg2, spacing, pid)

            if None in [mad_ms, angles, area, mvth]:
                continue

            writer.writerow({
                "pid": pid,
                "3ch_MADMS": f"{mad_ms:.3f}",
                "Alpha": f"{angles[0]:.2f}",
                "Beta": f"{angles[1]:.2f}",
                "Theta": f"{angles[2]:.2f}",
                "AMVT": f"{area:.2f}",
                "HMVT": f"{mvth:.2f}"
            })