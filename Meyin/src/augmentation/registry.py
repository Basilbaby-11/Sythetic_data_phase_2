from .basic import *
from .imbalance import *
from .generative import *

AUGS = {
    "gaussian_noise": aug_gaussian_noise,
    "multiplicative_noise": aug_multiplicative_noise,
    "feature_swap": aug_feature_swap_between_rows,
    "column_permutation": aug_column_permutation,
    "feature_dropout": aug_feature_dropout,
    "mixup": aug_mixup,
    "shuffle_within_class": aug_shuffle_rows_within_class,
    "random_oversample": aug_random_oversample_with_replacement,
    "smote": aug_smote,
    "adasyn": aug_adasyn,
    "borderline_smote": aug_borderline_smote,
    "smote_enn": aug_smote_enn,
    "kde_sampling": aug_kde_sampling_per_class,
    #"ctgan": aug_ctgan,
    #"sdv_gaussian": aug_sdv_gaussiancopula,
}
