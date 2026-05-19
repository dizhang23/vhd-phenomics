import nibabel as nib
import numpy as np
from skimage.measure import label, regionprops
import networkx as nx
import csv
from scipy.spatial.distance import euclidean
import os


def get_AMLL(binary_data, pixel_spacing):
    """
    Compute AMLL (Adaptive Maximum Line Length).

    Case 1: single connected component -> graph-based longest shortest path (Dijkstra)
    Case 2: multiple components -> maximum Euclidean distance between all components
    """

    labeled_data = label(binary_data)
    regions = regionprops(labeled_data)
    num_regions = len(regions)

    if num_regions < 1:
        return None

    # =========================
    # Case 1: single contour
    # =========================
    if num_regions == 1:

        coords = regions[0].coords
        coords_set = set(map(tuple, coords))

        # 8-connected graph
        G = nx.Graph()
        directions = [
            (0, 1), (0, -1), (1, 0), (-1, 0),
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]

        for p in coords:
            for dx, dy in directions:
                n = (p[0] + dx, p[1] + dy, p[2])

                if n in coords_set:
                    w = 1 if abs(dx) + abs(dy) == 1 else np.sqrt(2)
                    G.add_edge(tuple(p), n, weight=w)

        all_paths = dict(nx.all_pairs_dijkstra_path_length(G))

        max_dist = 0

        for _, targets in all_paths.items():
            for _, dist in targets.items():
                if dist > max_dist:
                    max_dist = dist

        return round(max_dist * pixel_spacing[0], 3)

    # =========================
    # Case 2: multiple contours
    # =========================
    all_coords = [r.coords for r in regions]

    max_dist = 0

    for i in range(len(all_coords)):
        for j in range(i + 1, len(all_coords)):
            for p1 in all_coords[i]:
                for p2 in all_coords[j]:

                    d = euclidean(p1[:2], p2[:2])

                    if d > max_dist:
                        max_dist = d

    return round(max_dist * pixel_spacing[0], 3)


if __name__ == "__main__":

    # =========================
    # Config (edit here only)
    # =========================
    base_dir = "./data"

    nii_dir = os.path.join(base_dir, "nii")

    id_file = os.path.join(base_dir, "id_list.txt")

    output_csv = os.path.join(base_dir, "model_38_LAML.csv")

    # =========================
    # Load IDs
    # =========================
    id_list = []
    with open(id_file, "r") as f:
        for line in f:
            id_list.append(line.strip())

    # =========================
    # Load files
    # =========================
    nii_files = [f for f in os.listdir(nii_dir) if f.endswith(".nii.gz")]

    # =========================
    # Write CSV
    # =========================
    with open(output_csv, "w", newline="") as csvfile:

        writer = csv.DictWriter(csvfile, fieldnames=["pid", "LAML"])
        writer.writeheader()

        for nii_file in nii_files:

            nii_path = os.path.join(nii_dir, nii_file)

            filename_id = nii_file[:-7][4:]
            pid = id_list[int(filename_id) - 1]

            print("Processing:", filename_id)

            nii = nib.load(nii_path)
            data = nii.get_fdata()
            spacing = nii.header.get_zooms()[:2]

            seg = (data == 1).astype(np.uint8)

            if np.sum(seg) < 2:
                continue

            val = get_AMLL(seg, spacing)

            if val is None:
                continue

            writer.writerow({
                "pid": pid,
                "LAML": f"{val:.3f}"
            })

    print("Done:", output_csv)