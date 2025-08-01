import os
import glob
import numpy as np
from natsort import natsorted
from collections import defaultdict
import re
from multiprocessing import Pool, cpu_count

import nibabel as nib
from nilearn import datasets, masking, image
from scipy.spatial.distance import pdist, squareform
from rsatoolbox.util.searchlight import (
    get_volume_searchlight,
    get_searchlight_RDMs,
    evaluate_models_searchlight
)
from rsatoolbox.model import ModelFixed
from rsatoolbox.inference import eval_fixed

from nilearn.plotting import plot_roi, plot_stat_map
import seaborn as sns
import matplotlib.pyplot as plt


def create_dataset(image_paths):
    labels = []
    reference_img = nib.load(image_paths[0]).get_fdata()
    x, y, z = reference_img.shape
    data = np.zeros((len(image_paths), x, y, z))

    for x_, im in enumerate(image_paths):
        label = im.split("/")[-1].split("_")[-3] + "_" + im.split("/")[-1].split("_")[-2]
        print("contrast loaded:\t", label)
        labels.append(label)
        data[x_] = image.smooth_img(nib.load(im), 1).get_fdata()
    return data, labels


def fisher_r_to_z(x):
    return np.clip(np.arctanh(x), -1, 1)


def np2nii(img, scores, filename):
    header = nib.Nifti1Header()
    affine = img.affine
    nii_file = nib.Nifti1Image(scores, affine, header)
    nib.save(nii_file, filename)
    return nii_file


def upper_tri(RDM):
    m = RDM.shape[0]
    r, c = np.triu_indices(m, 1)
    return RDM[r, c]


def get_label(path, desired_order):
    for label in desired_order:
        if label in path:
            return label
    return "zzz"


def process_one_run(args):
    sub, run = args

    try:
        print(f"Processing sub-{sub}, run-{run} ...")

        radius = 2
        eval_metric = "spearman"
        hemi = "left"
        use_atlas = "lindi"
        roi_name = "left_hippocampus"
        desired_order = [
            "passive-naive_SE", "passive-naive_SU", "passive-naive_LE", "passive-naive_LU",
            "passive-trained_SE", "passive-trained_SU", "passive-trained_LE", "passive-trained_LU"
        ]

        out_dir = os.path.join("derivatives", "rsa_output", "run-wise", f"sub-{sub}")
        os.makedirs(out_dir, exist_ok=True)
        out_mask_dir = os.path.join("derivatives", "gm_masks")
        os.makedirs(out_mask_dir, exist_ok=True)

        if not os.path.exists(os.path.join("derivatives", "first_level", f"sub-{sub}")):
            print(f"skipping sub-{sub}, path not found ...")
            return

        nifti_f = glob.glob(os.path.join("derivatives", "first_level", f"sub-{sub}", f"*run-{run}.nii"))
        nifti_f = sorted(nifti_f, key=lambda x: desired_order.index(get_label(x, desired_order)) if get_label(x, desired_order) in desired_order else float("inf"))
        nifti_f = [f for f in nifti_f if "active" not in f]
        nifti_f = natsorted(nifti_f)

        data, rsa_labels = create_dataset(nifti_f)

        gm_prob_mask = image.load_img(
            os.path.join("derivatives", "first_level", f"sub-{sub}_space-MNI152NLin2009cAsym_label-GM_probseg.nii.gz")
        )

        combined_mask = image.load_img(
            os.path.join("derivatives", "target_rois", f"passive-naive_{roi_name}_binary.nii")
        )

        plot_roi(
            combined_mask,
            display_mode="ortho",
            bg_img=datasets.load_mni152_template(),
            draw_cross=False,
            black_bg=False,
            colorbar=False
        )
        plt.savefig(os.path.join(out_dir, f"sub-{sub}_run-{run}_roi-{roi_name}.png"))
        plt.close()

        gm_mask_thresh = image.math_img("img >= 0.2", img=gm_prob_mask)

        condition_dict = defaultdict(list)
        condition_pattern = re.compile(r"con_\d+_(.+?)_run-\d+\.nii")

        for path in nifti_f:
            match = condition_pattern.search(path)
            if match:
                condition = match.group(1)
                condition_dict[condition].append(path)

        patterns_roi = []
        condition_labels = []

        for condition in sorted(condition_dict.keys()):
            paths = condition_dict[condition]
            masked_runs = [masking.apply_mask(image.load_img(p), combined_mask).ravel() for p in paths]
            condition_avg = np.mean(np.vstack(masked_runs), axis=0)
            patterns_roi.append(condition_avg)
            condition_labels.append(condition)

        patterns_roi = np.vstack(patterns_roi)
        gm_prob_mask_res = image.resample_to_img(gm_mask_thresh, nifti_f[0], interpolation="nearest")
        mask_data = gm_prob_mask_res.get_fdata()
        x, y, z = mask_data.shape

        nib.save(gm_prob_mask_res, os.path.join(out_mask_dir, f"sub-{sub}_group-resampled_gm_mask.nii.gz"))

        parit_matrix = squareform(pdist(patterns_roi, metric="euclidean"))

        plt.figure(figsize=(10, 8))
        sns.heatmap(parit_matrix, cmap="RdBu_r", xticklabels=desired_order, yticklabels=desired_order, square=True)
        plt.title(f"RDM (ROI: {roi_name}, Sq. Euclidean Distance)", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"sub-{sub}_run-{run}_roi-{roi_name}-rdm.png"))
        plt.close()

        data_2d = data.reshape([data.shape[0], -1])
        centers, neighbors = get_volume_searchlight(gm_prob_mask_res.get_fdata(), radius=radius, threshold=0.)

        sl_rdms = get_searchlight_RDMs(
            np.nan_to_num(data_2d, nan=0),
            centers,
            neighbors,
            rsa_labels,
            method="euclidean"
        )

        fixed_model = ModelFixed("fixed model", upper_tri(parit_matrix))

        eval_results = evaluate_models_searchlight(
            sl_RDM=sl_rdms,
            models=fixed_model,
            eval_function=eval_fixed,
            method=eval_metric,
            n_jobs=1
        )

        eval_score = [float(e.evaluations) for e in eval_results]
        eval_score_array = np.array(eval_score)

        RDM_brain = np.zeros([x * y * z])
        RDM_brain[list(sl_rdms.rdm_descriptors["voxel_index"])] = eval_score
        RDM_brain = RDM_brain.reshape([x, y, z])

        plot_img = image.new_img_like(gm_prob_mask_res, RDM_brain)

        fig = plt.figure(figsize=(12, 3))
        plot_stat_map(
            image.smooth_img(plot_img, 0),
            colorbar=True,
            display_mode="mosaic",
            draw_cross=False,
            figure=fig,
            cmap="RdBu_r",
            annotate=False
        )
        plt.savefig(os.path.join(out_dir, f"sub-{sub}_run-{run}_roi-{roi_name}_whole-brain-mosaic.png"))
        plt.close()

        np2nii(image.smooth_img(plot_img, 0), RDM_brain, os.path.join(out_dir, f"sub-{sub}_run-{run}_roi-{roi_name}_correlation-map.nii.gz"))

    except Exception as e:
        print(f"error in sub-{sub} run-{run}: {e}")

if __name__ == "__main__":
    sub_list = [f"{i:03d}" for i in range(9, 55)]
    run_range = range(1, 5)
    tasks = [(sub, run) for run in run_range for sub in sub_list]
    n_jobs = min(cpu_count(), 8)

    with Pool(processes=n_jobs) as pool:
        pool.map(process_one_run, tasks)
