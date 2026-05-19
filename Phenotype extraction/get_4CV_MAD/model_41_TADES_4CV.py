import csv
import os
import numpy as np
import nibabel as nib
import cv2
from scipy.spatial.distance import pdist, squareform


def get_MAD(label1, label2, pixel_spacing):
    """
    Compute Maximum Annular Distance (MAD) between two segmentation masks.
    """

    # Extract contours
    contours_label1, _ = cv2.findContours(
        label1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    contours_label2, _ = cv2.findContours(
        label2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    def find_max_contour_index(contours):
        areas = [cv2.contourArea(c) for c in contours]
        return np.argmax(np.array(areas))

    # Select largest contours
    max_c1 = contours_label1[find_max_contour_index(contours_label1)]
    max_c2 = contours_label2[find_max_contour_index(contours_label2)]

    c1 = max_c1.reshape(-1, 2)
    c2 = max_c2.reshape(-1, 2)

    # Build boundary adjacency map (1-pixel contact points)
    mask = np.zeros_like(label1)

    for x1, y1 in c1:
        for x2, y2 in c2:
            if np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) == 1:
                mask[y1, x1] = 255

    coords = np.where(mask == 255)
    points = np.column_stack((coords[1], coords[0]))

    # No valid points
    if len(points) < 2:
        return None

    dist_matrix = squareform(pdist(points))
    i, j = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)

    try:
        p1, p2 = points[i], points[j]
    except IndexError:
        return None

    max_dist = np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    return round(max_dist * pixel_spacing[0], 2)


if __name__ == "__main__":

    # =========================
    # Config (EDIT ONLY HERE)
    # =========================
    base_dir = "./data"
    nii_dir = os.path.join(base_dir, "nii")
    id_txt = os.path.join(base_dir, "id_list.txt")
    output_csv = os.path.join(base_dir, "model_41_TADES_4ch.csv")

    # =========================
    # Load ID mapping
    # =========================
    id_list = []
    with open(id_txt, "r") as f:
        for line in f:
            id_list.append(line.strip())

    # =========================
    # Collect files
    # =========================
    nii_files = [f for f in os.listdir(nii_dir) if f.endswith(".nii.gz")]

    # =========================
    # Write CSV
    # =========================
    with open(output_csv, "w", newline="") as csvfile:

        writer = csv.DictWriter(csvfile, fieldnames=["pid", "4ch_TADES"])
        writer.writeheader()

        for nii_file in nii_files:

            nii_path = os.path.join(nii_dir, nii_file)

            # Extract index from filename
            filename_id = nii_file[:-7][4:]
            pid = id_list[int(filename_id) - 1]

            print("Processing:", filename_id)

            nii = nib.load(nii_path)
            data = nii.get_fdata()
            spacing = nii.header.get_zooms()[:2]

            # Label extraction (4-ch setting)
            label1 = (data == 3).astype(np.uint8)
            label2 = (data == 4).astype(np.uint8)

            # Filter small structures
            if np.sum(label1) < 50 or np.sum(label2) < 50:
                continue

            value = get_MAD(label1, label2, spacing)

            if value is None:
                continue

            writer.writerow({
                "pid": pid,
                "4ch_TADES": f"{value:.3f}"
            })

    print("Done:", output_csv)