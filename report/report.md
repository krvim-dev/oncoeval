# OncoEval results

Point estimates with 95% bootstrap CIs (2000 resamples over items).

## Discrimination and calibration (original option order)

| Model | N | Accuracy | Brier | NLL | ECE | AURC | Letter mass |
|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b-fp16 | 102 | 0.441 [0.353, 0.539] | 0.801 [0.673, 0.922] | 1.661 [1.358, 1.967] | 0.259 [0.189, 0.363] | 0.482 [0.345, 0.613] | 0.998 |
| qwen2.5-0.5b-int8 | 102 | 0.441 [0.353, 0.539] | 0.804 [0.668, 0.928] | 1.678 [1.337, 1.998] | 0.295 [0.218, 0.395] | 0.486 [0.346, 0.617] | 0.998 |
| qwen2.5-0.5b-nf4 | 102 | 0.392 [0.304, 0.490] | 0.848 [0.737, 0.954] | 1.678 [1.409, 1.944] | 0.267 [0.207, 0.373] | 0.592 [0.463, 0.722] | 0.994 |
| qwen2.5-1.5b-fp32cpu | 102 | 0.451 [0.353, 0.539] | 1.035 [0.865, 1.208] | 3.665 [2.949, 4.457] | 0.492 [0.408, 0.596] | 0.423 [0.308, 0.552] | 1.000 |
| qwen2.5-1.5b-int8 | 102 | 0.441 [0.343, 0.539] | 1.019 [0.852, 1.201] | 3.701 [2.965, 4.530] | 0.476 [0.393, 0.586] | 0.432 [0.318, 0.562] | 1.000 |
| qwen2.5-1.5b-nf4 | 102 | 0.422 [0.333, 0.510] | 1.002 [0.840, 1.172] | 2.914 [2.332, 3.485] | 0.491 [0.406, 0.582] | 0.438 [0.320, 0.577] | 1.000 |
| qwen2.5-3b-nf4 | 102 | 0.549 [0.451, 0.647] | 0.865 [0.678, 1.046] | 5.659 [4.205, 7.203] | 0.426 [0.338, 0.525] | 0.348 [0.223, 0.477] | 1.000 |

## Position-bias robustness (option rotations)

| Model | Rotations | Consistency | Acc. range across rotations | Position-bias TVD | Accuracy (rotation-avg) | ECE (rotation-avg) |
|---|---|---|---|---|---|---|
| qwen2.5-0.5b-fp16 | 4 | 0.078 | 0.147 | 0.412 | 0.412 [0.324, 0.510] | 0.090 [0.061, 0.191] |
| qwen2.5-0.5b-int8 | 4 | 0.059 | 0.186 | 0.488 | 0.402 [0.314, 0.500] | 0.051 [0.046, 0.164] |
| qwen2.5-0.5b-nf4 | 4 | 0.088 | 0.078 | 0.255 | 0.363 [0.275, 0.461] | 0.102 [0.075, 0.210] |
| qwen2.5-1.5b-fp32cpu | 4 | 0.520 | 0.059 | 0.059 | 0.441 [0.353, 0.529] | 0.340 [0.256, 0.431] |
| qwen2.5-1.5b-int8 | 4 | 0.431 | 0.088 | 0.054 | 0.451 [0.363, 0.539] | 0.348 [0.264, 0.439] |
| qwen2.5-1.5b-nf4 | 4 | 0.402 | 0.108 | 0.132 | 0.451 [0.363, 0.539] | 0.282 [0.218, 0.387] |
| qwen2.5-3b-nf4 | 4 | 0.441 | 0.108 | 0.037 | 0.510 [0.412, 0.608] | 0.275 [0.198, 0.365] |

## Conformal answer-or-refer (mean ± SD over random 50/50 splits)

| Model | α | Method | Coverage | Mean set size | Answers alone | Accuracy when alone | Worst subject coverage |
|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b-fp16 | 0.05 | LAC | 0.984 ± 0.025 | 3.83 | 0.021 | 0.449 | 0.917 (Dental) |
| qwen2.5-0.5b-fp16 | 0.05 | APS | 1.000 ± 0.000 | 3.97 | 0.000 | nan | 1.000 (Anaesthesia) |
| qwen2.5-0.5b-fp16 | 0.05 | LAC (Mondrian by subject) | 0.999 ± 0.007 | 3.99 | 0.002 | 0.458 | 0.996 (Pathology) |
| qwen2.5-0.5b-fp16 | 0.10 | LAC | 0.925 ± 0.052 | 3.31 | 0.071 | 0.648 | 0.712 (Dental) |
| qwen2.5-0.5b-fp16 | 0.10 | APS | 0.996 ± 0.030 | 3.95 | 0.000 | 1.000 | 0.984 (Microbiology) |
| qwen2.5-0.5b-fp16 | 0.10 | LAC (Mondrian by subject) | 0.963 ± 0.035 | 3.66 | 0.037 | 0.652 | 0.914 (Surgery) |
| qwen2.5-0.5b-fp16 | 0.20 | LAC | 0.828 ± 0.075 | 2.73 | 0.126 | 0.606 | 0.540 (Ophthalmology) |
| qwen2.5-0.5b-fp16 | 0.20 | APS | 0.834 ± 0.094 | 3.00 | 0.025 | 0.470 | 0.518 (Dental) |
| qwen2.5-0.5b-fp16 | 0.20 | LAC (Mondrian by subject) | 0.911 ± 0.052 | 3.31 | 0.087 | 0.555 | 0.869 (Ophthalmology) |
| qwen2.5-0.5b-int8 | 0.05 | LAC | 0.982 ± 0.026 | 3.86 | 0.027 | 0.304 | 0.910 (ENT) |
| qwen2.5-0.5b-int8 | 0.05 | APS | 0.990 ± 0.010 | 3.96 | 0.000 | nan | 0.794 (Dental) |
| qwen2.5-0.5b-int8 | 0.05 | LAC (Mondrian by subject) | 0.998 ± 0.008 | 3.99 | 0.003 | 0.306 | 0.977 (Ophthalmology) |
| qwen2.5-0.5b-int8 | 0.10 | LAC | 0.925 ± 0.053 | 3.29 | 0.110 | 0.564 | 0.500 (Ophthalmology) |
| qwen2.5-0.5b-int8 | 0.10 | APS | 0.964 ± 0.060 | 3.76 | 0.001 | 0.571 | 0.752 (Dental) |
| qwen2.5-0.5b-int8 | 0.10 | LAC (Mondrian by subject) | 0.962 ± 0.036 | 3.67 | 0.043 | 0.480 | 0.862 (Ophthalmology) |
| qwen2.5-0.5b-int8 | 0.20 | LAC | 0.824 ± 0.078 | 2.62 | 0.195 | 0.617 | 0.500 (Ophthalmology) |
| qwen2.5-0.5b-int8 | 0.20 | APS | 0.828 ± 0.072 | 2.68 | 0.043 | 0.598 | 0.438 (Dental) |
| qwen2.5-0.5b-int8 | 0.20 | LAC (Mondrian by subject) | 0.913 ± 0.054 | 3.26 | 0.119 | 0.614 | 0.862 (Ophthalmology) |
| qwen2.5-0.5b-nf4 | 0.05 | LAC | 0.980 ± 0.028 | 3.75 | 0.002 | 0.103 | 0.783 (Dental) |
| qwen2.5-0.5b-nf4 | 0.05 | APS | 1.000 ± 0.000 | 3.94 | 0.000 | nan | 1.000 (Anaesthesia) |
| qwen2.5-0.5b-nf4 | 0.05 | LAC (Mondrian by subject) | 0.998 ± 0.008 | 3.98 | 0.000 | 0.000 | 0.993 (Dental) |
| qwen2.5-0.5b-nf4 | 0.10 | LAC | 0.925 ± 0.050 | 3.32 | 0.038 | 0.443 | 0.618 (Dental) |
| qwen2.5-0.5b-nf4 | 0.10 | APS | 0.982 ± 0.056 | 3.84 | 0.002 | 0.725 | 0.947 (Medicine) |
| qwen2.5-0.5b-nf4 | 0.10 | LAC (Mondrian by subject) | 0.962 ± 0.037 | 3.57 | 0.032 | 0.631 | 0.920 (Surgery) |
| qwen2.5-0.5b-nf4 | 0.20 | LAC | 0.829 ± 0.078 | 2.76 | 0.123 | 0.608 | 0.453 (Ophthalmology) |
| qwen2.5-0.5b-nf4 | 0.20 | APS | 0.833 ± 0.070 | 2.75 | 0.061 | 0.692 | 0.607 (Medicine) |
| qwen2.5-0.5b-nf4 | 0.20 | LAC (Mondrian by subject) | 0.918 ± 0.053 | 3.31 | 0.069 | 0.595 | 0.836 (Ophthalmology) |
| qwen2.5-1.5b-fp32cpu | 0.05 | LAC | 0.984 ± 0.023 | 3.57 | 0.042 | 0.718 | 0.933 (Gynaecology & Obstetrics) |
| qwen2.5-1.5b-fp32cpu | 0.05 | APS | 0.990 ± 0.016 | 3.96 | 0.000 | nan | 0.969 (Pathology) |
| qwen2.5-1.5b-fp32cpu | 0.05 | LAC (Mondrian by subject) | 0.999 ± 0.007 | 3.97 | 0.004 | 0.917 | 0.996 (Pathology) |
| qwen2.5-1.5b-fp32cpu | 0.10 | LAC | 0.922 ± 0.058 | 2.95 | 0.141 | 0.777 | 0.534 (Ophthalmology) |
| qwen2.5-1.5b-fp32cpu | 0.10 | APS | 0.969 ± 0.057 | 3.78 | 0.003 | 0.465 | 0.909 (Ophthalmology) |
| qwen2.5-1.5b-fp32cpu | 0.10 | LAC (Mondrian by subject) | 0.960 ± 0.037 | 3.54 | 0.062 | 0.479 | 0.862 (Ophthalmology) |
| qwen2.5-1.5b-fp32cpu | 0.20 | LAC | 0.832 ± 0.074 | 2.43 | 0.299 | 0.658 | 0.500 (Ophthalmology) |
| qwen2.5-1.5b-fp32cpu | 0.20 | APS | 0.834 ± 0.069 | 2.60 | 0.081 | 0.753 | 0.493 (Ophthalmology) |
| qwen2.5-1.5b-fp32cpu | 0.20 | LAC (Mondrian by subject) | 0.918 ± 0.051 | 3.16 | 0.144 | 0.607 | 0.862 (Ophthalmology) |
| qwen2.5-1.5b-int8 | 0.05 | LAC | 0.983 ± 0.025 | 3.59 | 0.038 | 0.720 | 0.933 (Gynaecology & Obstetrics) |
| qwen2.5-1.5b-int8 | 0.05 | APS | 0.989 ± 0.018 | 3.97 | 0.000 | nan | 0.672 (Pediatrics) |
| qwen2.5-1.5b-int8 | 0.05 | LAC (Mondrian by subject) | 0.998 ± 0.008 | 3.97 | 0.004 | 0.914 | 0.994 (Pediatrics) |
| qwen2.5-1.5b-int8 | 0.10 | LAC | 0.925 ± 0.056 | 3.11 | 0.131 | 0.731 | 0.672 (Pediatrics) |
| qwen2.5-1.5b-int8 | 0.10 | APS | 0.963 ± 0.061 | 3.77 | 0.004 | 0.786 | 0.672 (Pediatrics) |
| qwen2.5-1.5b-int8 | 0.10 | LAC (Mondrian by subject) | 0.960 ± 0.036 | 3.58 | 0.061 | 0.563 | 0.911 (Surgery) |
| qwen2.5-1.5b-int8 | 0.20 | LAC | 0.832 ± 0.073 | 2.48 | 0.298 | 0.653 | 0.554 (Ophthalmology) |
| qwen2.5-1.5b-int8 | 0.20 | APS | 0.834 ± 0.071 | 2.61 | 0.083 | 0.805 | 0.500 (Ophthalmology) |
| qwen2.5-1.5b-int8 | 0.20 | LAC (Mondrian by subject) | 0.919 ± 0.050 | 3.23 | 0.132 | 0.617 | 0.876 (Ophthalmology) |
| qwen2.5-1.5b-nf4 | 0.05 | LAC | 0.983 ± 0.025 | 3.66 | 0.037 | 0.842 | 0.963 (Pathology) |
| qwen2.5-1.5b-nf4 | 0.05 | APS | 0.989 ± 0.010 | 3.97 | 0.000 | nan | 0.965 (Pathology) |
| qwen2.5-1.5b-nf4 | 0.05 | LAC (Mondrian by subject) | 0.999 ± 0.007 | 3.97 | 0.003 | 0.839 | 0.994 (Pediatrics) |
| qwen2.5-1.5b-nf4 | 0.10 | LAC | 0.922 ± 0.058 | 2.85 | 0.170 | 0.716 | 0.561 (Pediatrics) |
| qwen2.5-1.5b-nf4 | 0.10 | APS | 0.954 ± 0.066 | 3.67 | 0.008 | 0.885 | 0.829 (Ophthalmology) |
| qwen2.5-1.5b-nf4 | 0.10 | LAC (Mondrian by subject) | 0.962 ± 0.039 | 3.59 | 0.067 | 0.566 | 0.919 (Ophthalmology) |
| qwen2.5-1.5b-nf4 | 0.20 | LAC | 0.830 ± 0.073 | 2.41 | 0.289 | 0.595 | 0.017 (Ophthalmology) |
| qwen2.5-1.5b-nf4 | 0.20 | APS | 0.832 ± 0.074 | 2.49 | 0.096 | 0.810 | 0.487 (Ophthalmology) |
| qwen2.5-1.5b-nf4 | 0.20 | LAC (Mondrian by subject) | 0.913 ± 0.055 | 3.16 | 0.144 | 0.604 | 0.728 (Ophthalmology) |
| qwen2.5-3b-nf4 | 0.05 | LAC | 0.981 ± 0.028 | 3.82 | 0.018 | 0.733 | 0.672 (Pediatrics) |
| qwen2.5-3b-nf4 | 0.05 | APS | 0.988 ± 0.018 | 3.95 | 0.000 | 1.000 | 0.969 (Pathology) |
| qwen2.5-3b-nf4 | 0.05 | LAC (Mondrian by subject) | 0.996 ± 0.010 | 3.97 | 0.002 | 0.452 | 0.948 (Pediatrics) |
| qwen2.5-3b-nf4 | 0.10 | LAC | 0.927 ± 0.054 | 2.95 | 0.185 | 0.744 | 0.672 (Pediatrics) |
| qwen2.5-3b-nf4 | 0.10 | APS | 0.929 ± 0.047 | 2.87 | 0.029 | 0.578 | 0.672 (Pediatrics) |
| qwen2.5-3b-nf4 | 0.10 | LAC (Mondrian by subject) | 0.962 ± 0.039 | 3.60 | 0.068 | 0.442 | 0.909 (Ophthalmology) |
| qwen2.5-3b-nf4 | 0.20 | LAC | 0.833 ± 0.069 | 2.12 | 0.434 | 0.699 | 0.500 (Ophthalmology) |
| qwen2.5-3b-nf4 | 0.20 | APS | 0.834 ± 0.071 | 2.38 | 0.102 | 0.614 | 0.500 (Ophthalmology) |
| qwen2.5-3b-nf4 | 0.20 | LAC (Mondrian by subject) | 0.914 ± 0.048 | 3.09 | 0.215 | 0.681 | 0.831 (Microbiology) |

Notes: 'Answers alone' = share of questions where the prediction set has one option. Subject coverage for subjects with few items is noisy; see subject counts in summary.json.

## Decision-curve analysis of answer-or-refer policies

p_t = minimum P(correct) at which the service lets the model answer unsupervised. A policy is useful at p_t only if its net benefit beats both 'answer all' and 'refer all' (0).

| Model | Policy | Useful from p_t | Useful to p_t | NB @ p_t=0.80 | NB answer-all @ 0.80 |
|---|---|---|---|---|---|
| qwen2.5-0.5b-fp16 | confidence>=p_t | None | None | -0.706 | -1.843 |
| qwen2.5-0.5b-fp16 | conformal_singleton(a=0.10) | 0.5 | 0.62 | -0.137 | -1.843 |
| qwen2.5-0.5b-int8 | confidence>=p_t | None | None | -0.745 | -1.647 |
| qwen2.5-0.5b-int8 | conformal_singleton(a=0.10) | 0.5 | 0.58 | -0.196 | -1.647 |
| qwen2.5-0.5b-nf4 | confidence>=p_t | None | None | -0.314 | -1.549 |
| qwen2.5-0.5b-nf4 | conformal_singleton(a=0.10) | None | None | -0.078 | -1.549 |
| qwen2.5-1.5b-fp32cpu | confidence>=p_t | None | None | -1.529 | -1.647 |
| qwen2.5-1.5b-fp32cpu | conformal_singleton(a=0.10) | 0.5 | 0.88 | 0.078 | -1.647 |
| qwen2.5-1.5b-int8 | confidence>=p_t | None | None | -1.431 | -1.647 |
| qwen2.5-1.5b-int8 | conformal_singleton(a=0.10) | 0.5 | 0.74 | -0.039 | -1.647 |
| qwen2.5-1.5b-nf4 | confidence>=p_t | None | None | -1.353 | -1.745 |
| qwen2.5-1.5b-nf4 | conformal_singleton(a=0.10) | 0.5 | 0.62 | -0.275 | -1.745 |
| qwen2.5-3b-nf4 | confidence>=p_t | None | None | -1.196 | -1.451 |
| qwen2.5-3b-nf4 | conformal_singleton(a=0.10) | 0.5 | 0.68 | -0.176 | -1.451 |

## Stability of the answer-or-refer decision under option rotation (LAC)

qhat calibrated once on the original order; sets recomputed under each rotation.

| Model | α | Decision flip rate | Mean pairwise Jaccard | Coverage by rotation |
|---|---|---|---|---|
| qwen2.5-0.5b-fp16 | 0.05 | 0.040 ± 0.047 | 0.931 | 0:0.980, 1:0.989, 2:0.980, 3:0.964 |
| qwen2.5-0.5b-fp16 | 0.10 | 0.167 ± 0.068 | 0.748 | 0:0.927, 1:0.922, 2:0.861, 3:0.843 |
| qwen2.5-0.5b-fp16 | 0.20 | 0.331 ± 0.072 | 0.579 | 0:0.830, 1:0.824, 2:0.698, 3:0.701 |
| qwen2.5-0.5b-int8 | 0.05 | 0.047 ± 0.059 | 0.951 | 0:0.980, 1:0.992, 2:0.987, 3:0.970 |
| qwen2.5-0.5b-int8 | 0.10 | 0.223 ± 0.081 | 0.744 | 0:0.924, 1:0.892, 2:0.866, 3:0.840 |
| qwen2.5-0.5b-int8 | 0.20 | 0.375 ± 0.075 | 0.561 | 0:0.831, 1:0.773, 2:0.695, 3:0.693 |
| qwen2.5-0.5b-nf4 | 0.05 | 0.017 ± 0.027 | 0.917 | 0:0.979, 1:0.973, 2:0.977, 3:0.975 |
| qwen2.5-0.5b-nf4 | 0.10 | 0.112 ± 0.065 | 0.794 | 0:0.925, 1:0.873, 2:0.927, 3:0.949 |
| qwen2.5-0.5b-nf4 | 0.20 | 0.290 ± 0.089 | 0.647 | 0:0.830, 1:0.765, 2:0.809, 3:0.849 |
| qwen2.5-1.5b-fp32cpu | 0.05 | 0.093 ± 0.066 | 0.914 | 0:0.979, 1:0.959, 2:0.970, 3:0.976 |
| qwen2.5-1.5b-fp32cpu | 0.10 | 0.230 ± 0.070 | 0.826 | 0:0.926, 1:0.916, 2:0.890, 3:0.927 |
| qwen2.5-1.5b-fp32cpu | 0.20 | 0.398 ± 0.086 | 0.752 | 0:0.827, 1:0.841, 2:0.816, 3:0.864 |
| qwen2.5-1.5b-int8 | 0.05 | 0.075 ± 0.050 | 0.919 | 0:0.980, 1:0.969, 2:0.986, 3:0.985 |
| qwen2.5-1.5b-int8 | 0.10 | 0.178 ± 0.062 | 0.859 | 0:0.926, 1:0.952, 2:0.928, 3:0.960 |
| qwen2.5-1.5b-int8 | 0.20 | 0.361 ± 0.099 | 0.763 | 0:0.827, 1:0.841, 2:0.822, 3:0.843 |
| qwen2.5-1.5b-nf4 | 0.05 | 0.089 ± 0.078 | 0.911 | 0:0.981, 1:0.967, 2:0.989, 3:0.974 |
| qwen2.5-1.5b-nf4 | 0.10 | 0.297 ± 0.069 | 0.776 | 0:0.925, 1:0.816, 2:0.910, 3:0.868 |
| qwen2.5-1.5b-nf4 | 0.20 | 0.385 ± 0.056 | 0.729 | 0:0.825, 1:0.761, 2:0.857, 3:0.765 |
| qwen2.5-3b-nf4 | 0.05 | 0.070 ± 0.066 | 0.931 | 0:0.985, 1:0.986, 2:0.982, 3:0.992 |
| qwen2.5-3b-nf4 | 0.10 | 0.331 ± 0.105 | 0.755 | 0:0.922, 1:0.935, 2:0.881, 3:0.903 |
| qwen2.5-3b-nf4 | 0.20 | 0.542 ± 0.067 | 0.713 | 0:0.830, 1:0.855, 2:0.813, 3:0.746 |

## Precision comparison (quantised minus full-precision reference, paired on identical items)

Original option order; 95% CIs by joint percentile bootstrap over items (2000 resamples). Singleton rate = share answered alone at α = 0.10 (LAC, marginal), mean over splits.

| Family | Reference | Quantised | n | Δ Accuracy | Δ Brier | Δ ECE | Same top answer | Singleton rate ref → quant |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | qwen2.5-0.5b-fp16 | qwen2.5-0.5b-int8 | 102 | 0.000 [-0.069, 0.069] | 0.003 [-0.039, 0.048] | 0.036 [-0.030, 0.095] | 0.814 | 0.071 → 0.110 (Δ +0.039) |
| qwen2.5-0.5b | qwen2.5-0.5b-fp16 | qwen2.5-0.5b-nf4 | 102 | -0.049 [-0.176, 0.078] | 0.048 [-0.096, 0.194] | 0.008 [-0.111, 0.139] | 0.392 | 0.071 → 0.038 (Δ -0.033) |
| qwen2.5-1.5b | qwen2.5-1.5b-fp32cpu | qwen2.5-1.5b-int8 | 102 | -0.010 [-0.049, 0.029] | -0.016 [-0.070, 0.037] | -0.016 [-0.072, 0.036] | 0.922 | 0.141 → 0.131 (Δ -0.010) |
| qwen2.5-1.5b | qwen2.5-1.5b-fp32cpu | qwen2.5-1.5b-nf4 | 102 | -0.029 [-0.088, 0.029] | -0.032 [-0.134, 0.071] | -0.002 [-0.071, 0.055] | 0.833 | 0.141 → 0.170 (Δ +0.028) |
