#!/bin/bash

# group-lvl hyperparameters
threshold=0.95
permutations=5000
base_dir="/home/exp-psy/Desktop/sfb_proj/derivatives/rsa_output/sub-*"
output_path="/home/exp-psy/Desktop/sfb_proj/derivatives/rsa_output/perm-results"
smoothed_dir="${output_path}/smoothed_4mm"

echo "creating folders ..."
mkdir -p "${output_path}"
mkdir -p "${smoothed_dir}"

# echo "smoothing each subject file at 4mm FWHM ..."
# # Convert FWHM to sigma for Gaussian kernel: sigma = FWHM / (2 * sqrt(2 * ln(2))) ≈ FWHM / 2.3548
# # sigma=$(echo "scale=4; 4 / 2.3548" | bc) # 4mm
# sigma=$(echo "scale=4; 2 / 2.3548" | bc) # 2mm

# for file in ${base_dir}/sub-*.nii.gz; do
#     filename=$(basename "$file")
#     output_file="${smoothed_dir}/${filename}"

#     echo "  smoothing $filename ..."
#     fslmaths "$file" -s "$sigma" "$output_file"
# done

echo "merging smoothed maps ..."
fslmerge -t "${output_path}/input_merged" ${base_dir}/sub-*.nii.gz # ${smoothed_dir}/sub-*.nii.gz

# run permutation test using FSL randomise
echo "starting permutation test ..."
randomise -i ${output_path}/input_merged -o ${output_path}/perm-sfb-cuetarget -1 -T -v 5 -n ${permutations}

# threshold the result
echo "combining TFCE-corrected results with threshold=${threshold} ..."
fslmaths ${output_path}/perm-sfb-cuetarget_tfce_corrp_tstat1.nii.gz -thr ${threshold} -bin -mul ${output_path}/perm-sfb-cuetarget_tstat1.nii.gz ${output_path}/results-sfb-cuetarget_group_level

# extract cluster info
echo "Extracting cluster information ..."
cluster --in=${output_path}/results-sfb-cuetarget_group_level \
        --thresh=0.001 \
        --oindex=${output_path}/results-sfb-cuetarget_cluster_index \
        --olmax=${output_path}/results-sfb-cuetarget_cluster_lmax.txt \
        --osize=${output_path}/results-sfb-cuetarget_cluster_size
echo "done."
