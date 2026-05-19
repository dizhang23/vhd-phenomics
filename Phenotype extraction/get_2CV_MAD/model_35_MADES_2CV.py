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

    # Extract contours from the two labels
    contours_label1, _ = cv2.findContours(
        label1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    contours_label2, _ = cv2.findContours(
        label2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    def find_max_contour_index(contours):
        """
        Find the contour index with the largest area.
        """
        area = [cv2.contourArea(contour) for contour in contours]
        return np.argmax(np.array(area))

    # Select the largest contour for each label
    max_label1_index = find_max_contour_index(contours_label1)
    max_label2_index = find_max_contour_index(contours_label2)

    max_contour_label1 = contours_label1[max_label1_index]
    max_contour_label2 = contours_label2[max_label2_index]

    # Convert contours to NumPy arrays
    contour1_array = max_contour_label1.reshape(-1, 2)
    contour2_array = max_contour_label2.reshape(-1, 2)

    # Create an empty image for storing adjacent contour points
    distance_image = np.zeros_like(label1)

    # Identify contour points separated by 1 pixel
    for point1 in contour1_array:
        x1, y1 = point1

        for point2 in contour2_array:
            x2, y2 = point2

            if np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) == 1:
                distance_image[y1, x1] = 255

    # Extract coordinates of valid points
    coords = np.where(distance_image == 255)

    y_coords = coords[0]
    x_coords = coords[1]

    points = np.column_stack((x_coords, y_coords))

    # Compute pairwise distances
    distances = squareform(pdist(points))

    # Find the two farthest points
    max_dist_indices = np.unravel_index(
        np.argmax(distances),
        distances.shape
    )

    point1_index, point2_index = max_dist_indices

    try:
        point1 = points[point1_index]
        point2 = points[point2_index]

    except IndexError:
        print("IndexError: Unable to find valid points. Skipping current case.")
        return None

    # Compute Euclidean distance
    max_distance = np.sqrt(
        (point1[0] - point2[0]) ** 2 +
        (point1[1] - point2[1]) ** 2
    )

    # Convert to millimeters
    MAD_ED = round(max_distance * pixel_spacing[0], 2)

    return MAD_ED


if __name__ == "__main__":

    # =========================
    # Input and output paths
    # =========================

    base_dir = "./data"

    nii_folder = os.path.join(base_dir, "nii_files")

    id_txt_path = os.path.join(base_dir, "id_list.txt")

    output_csv_path = os.path.join(base_dir, "results.csv")

    # =========================
    # Load patient ID list
    # =========================

    id_list = []

    with open(id_txt_path, "r") as id_file:
        for line in id_file:
            id_list.append(line.strip())

    # =========================
    # Get all NIfTI files
    # =========================

    nii_files = [
        file for file in os.listdir(nii_folder)
        if file.endswith(".nii.gz")
    ]

    # =========================
    # Write output CSV
    # =========================

    with open(output_csv_path, "w", newline="") as csvfile:

        fieldnames = ["pid", "2ch_MADES"]

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()

        # Process each NIfTI file
        for nii_file in nii_files:

            nii_file_path = os.path.join(nii_folder, nii_file)

            # Extract case ID from filename
            filename_id = nii_file[:-7][4:]

            # Map case ID to patient ID
            filename_pid = id_list[int(filename_id) - 1]

            print(filename_id)

            # Load NIfTI image
            nii_img = nib.load(nii_file_path)

            # Get pixel spacing
            pixel_spacing = nii_img.header.get_zooms()[:2]

            # Extract segmentation masks
            seg_arr_label1 = (
                nii_img.get_fdata() == 1
            ).astype(np.uint8)

            seg_arr_label2 = (
                nii_img.get_fdata() == 2
            ).astype(np.uint8)

            # Compute mask sizes
            sum_label1 = np.sum(seg_arr_label1)
            sum_label2 = np.sum(seg_arr_label2)

            # Skip small segmentations
            if sum_label1 < 50 or sum_label2 < 50:
                print(
                    "Label 1 or Label 2 contains fewer than 50 pixels. "
                    "Skipping current case."
                )
                continue

            # Compute MAD metric
            mad_ED = get_MAD(
                seg_arr_label1,
                seg_arr_label2,
                pixel_spacing
            )

            # Skip invalid cases
            if mad_ED is None:
                continue

            # Save result
            writer.writerow({
                "pid": filename_pid,
                "2ch_MADES": "{:.3f}".format(mad_ED)
            })

    print(f"Results saved to: {output_csv_path}")