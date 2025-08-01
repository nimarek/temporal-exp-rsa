import os
import glob
import pandas as pd
import numpy as np
from nilearn.glm.second_level import SecondLevelModel
from nilearn.image import load_img, mean_img, smooth_img
from nilearn.glm import threshold_stats_img
from nilearn.plotting import plot_stat_map

import matplotlib.pyplot as plt

# Set paths
input_pattern = "/home/exp-psy/Desktop/sfb_proj/derivatives/rsa_output/sub-*/sub-*_correlation-map.nii.gz"
output_dir = "/home/exp-psy/Desktop/sfb_proj/derivatives"
output_img_path = os.path.join(output_dir, "group_level_zmap_FWE05.nii.gz")
output_plot_path = os.path.join(output_dir, "group_level_zmap_FWE05.png")

# Load all subject images
file_paths = sorted(glob.glob(input_pattern))
imgs = [load_img(p) for p in file_paths]

plot_stat_map(smooth_img(mean_img(imgs), 2), threshold=0.1)
plt.show()

# # get data
# data = mean_img(imgs).get_fdata()

# # Mask NaNs if present
# data = np.nan_to_num(data)

# # Compute min and max
# min_val = np.min(data)
# max_val = np.max(data)

# print(f"Minimum voxel value: {min_val}")
# print(f"Maximum voxel value: {max_val}")

# # Create second-level model design matrix
# n_subjects = len(imgs)
# design_matrix = pd.DataFrame([1] * n_subjects, columns=["intercept"])

# # Fit second-level model
# second_level_model = SecondLevelModel()
# second_level_model = second_level_model.fit(imgs, design_matrix=design_matrix)

# # Compute z-map
# z_map = second_level_model.compute_contrast(output_type='z_score')

# # Apply FWE correction
# thresholded_map, threshold = threshold_stats_img(
#     z_map, alpha=0.05, height_control='bonferroni', cluster_threshold=0, two_sided=True
# )

# # Save thresholded z-map
# thresholded_map.to_filename(output_img_path)

# # Plot and save
# plot_stat_map(
#     thresholded_map,
#     title=f"Group-level Z map (FWE-corrected, α=0.05)",
#     threshold=threshold,
#     display_mode='ortho',
#     colorbar=True,
#     output_file=output_plot_path
# )

# print(f"Saved FWE-corrected z-map to: {output_img_path}")
# print(f"Saved plot to: {output_plot_path}")
