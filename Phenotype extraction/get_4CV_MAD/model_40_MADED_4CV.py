import csv
import os
import numpy as np
import nibabel as nib
import cv2
from scipy.spatial.distance import pdist, squareform


def get_MAD(label1, label2, pixel_spacing):
    """
    Compute the maximum annular distance (MAD) between two segmentation labels.
    """

    # Extract contours from both labels
    contours_label1, _ = cv2.findContours(
        label1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    contours_label2, _ = cv2.findContours(
        label2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    def find_max_contour_index(contours):
        """
        Return index of largest contour by area.
        """
        area = [cv2.contourArea(contour) for contour in contours]
        return np.argmax(np.array(area))

    # Select largest contours
    max_label1_index = find_max_contour_index(contours_label1)
    max_label2_index = find_max_contour_index(contours_label2)

    max_contour_label1 = contours_label1[max_label1_index]
    max_contour_label2 = contours_label2[max_label2_index]

    # Convert contours to arrays
    contour1_array = max_contour_label1.reshape(-1, 2)
    contour2_array = max_contour_label2.reshape(-1, 2)

    # Create blank image for adjacency detection
    distance_image = np.zeros_like(label1)

    # Detect points with pixel distance == 1
    for point1 in contour1_array:
        x1, y1 = point1

        for point2 in contour2_array:
            x2, y2 = point2

            if np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) == 1:
                distance_image[y1, x1] = 255

    # Extract valid coordinates
    coords = np.where(distance_image == 255)

    y_coords = coords[0]
    x_coords = coords[1]

    points = np.column_stack((x_coords, y_coords))

    # Compute distance matrix
    distances = squareform(pdist(points))

    # Find farthest pair
    max_dist_indices = np.unravel_index(
        np.argmax(distances),
        distances.shape
    )

    point1_index, point2_index = max_dist_indices

    try:
        point1 = points[point1_index]
        point2 = points[point2_index]

    except IndexError:
        print("IndexError: No valid contour points. Skipping case.")
        return None

    # Euclidean distance
    max_distance = np.sqrt(
        (point1[0] - point2[0]) ** 2 +
        (point1[1] - point2[1]) ** 2
    )

    # Convert to millimeters
    MAD_ED = round(max_distance * pixel_spacing[0], 2)

    return MAD_ED


if __name__ == "__main__":

    # =========================
    # Paths (edit only here)
    # =========================

    base_dir = "./data"

    nii_folder = os.path.join(base_dir, "nii_files")

    id_txt_path = os.path.join(base_dir, "id_list.txt")

    output_csv_path = os.path.join(base_dir, "results.csv")

    # =========================
    # Load ID list
    # =========================

    id_list = []

    with open(id_txt_path, "r") as id_file:
        for line in id_file:
            id_list.append(line.strip())

    # =========================
    # Get NIfTI files
    # =========================

    nii_files = [
        file for file in os.listdir(nii_folder)
        if file.endswith(".nii.gz")
    ]

    # =========================
    # Write CSV
    # =========================

    with open(output_csv_path, "w", newline="") as csvfile:

        fieldnames = ["pid", "4ch_MADED"]

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()

        for nii_file in nii_files:

            nii_file_path = os.path.join(nii_folder, nii_file)

            # Extract case ID
            filename_id = nii_file[:-7][4:]

            filename_pid = id_list[int(filename_id) - 1]

            print(filename_id)

            # Load image
            nii_img = nib.load(nii_file_path)

            pixel_spacing = nii_img.header.get_zooms()[:2]

            # Extract masks
            seg_arr_label1 = (
                nii_img.get_fdata() == 1
            ).astype(np.uint8)

            seg_arr_label2 = (
                nii_img.get_fdata() == 2
            ).astype(np.uint8)

            # Filter small regions
            sum_label1 = np.sum(seg_arr_label1)
            sum_label2 = np.sum(seg_arr_label2)

            if sum_label1 < 50 or sum_label2 < 50:
                print("Small label detected. Skipping case.")
                continue

            # Compute metric
            mad_ED = get_MAD(
                seg_arr_label1,
                seg_arr_label2,
                pixel_spacing
            )

            if mad_ED is None:
                continue

            writer.writerow({
                "pid": filename_pid,
                "4ch_MADED": "{:.3f}".format(mad_ED)
            })

    print(f"Saved: {output_csv_path}")
