import torch

SCM_PRIOR = {
    "n_min": 400,
    "n_max": 512,
    "d_min": 8,
    "d_max": 12,
    "test_frac": 0.15,
    "p_missing": 0.05,
    "num_roots": 5,
    "num_layers": 3,
    "final_width": 1,

    "connection_probs": (
        (0.25, 0.40),
        (0.55, 0.75),
    ),

    "source_prior_probs": (0.55, 0.20, 0.15, 0.10),
    "arity_probs": (2.5, 3.0, 3.0,),
    "unary_op_probs": (1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.5, 0.75),
    "binary_op_probs":(2.0, 2.0, 2.0, 1.5, 1.5),
    "ternary_op_probs": (3.0, 1.0, 1.0, 3.0, 1.5),
    "observation_type_probs": (6.5, 1.75, 1.75),
    "scale_min": 0.25,
    "scale_max": 4.0,
    "categorical_cardinalities": (2, 3, 4, 5, 6),
    "categorical_cardinality_probs": (0.40, 0.30, 0.18, 0.08, 0.04,),
    "min_samples_per_category": 8,
    "min_component_weight": 0.05,
    "observation_noise_scale": 0.03,
    "device":torch.device("cpu")
}


# OOD 1: deeper SCM
SCM_OOD_DEPTH = {
    **SCM_PRIOR,
    "num_layers": 5,
    "connection_probs": (
        (0.25, 0.40),
        (0.55, 0.75),
        (0.25, 0.40),
        (0.55, 0.75),
    ),
}


# OOD 2: sparser SCM
SCM_OOD_SPARSITY = {
    **SCM_PRIOR,
    "connection_probs": (
        (0.10, 0.20),
        (0.30, 0.45),
    ),
}


# OOD 3: different unary op distribution
SCM_OOD_MECHANISM = {
    **SCM_PRIOR,
    "unary_op_probs": (0.5, 0.5, 2.0, 3.0, 3.0, 2.0, 1.0, 3.0),
}


# OOD 4: higher observation noise
SCM_OOD_NOISE = {
    **SCM_PRIOR,
    "observation_noise_scale": 0.15,
}


# OOD 5: more missing data
SCM_OOD_MISSING = {
    **SCM_PRIOR,
    "p_missing": 0.25,
}

# OOD 6: more features
SCM_OOD_FEATURES = {
    **SCM_PRIOR,
    "d_min": 16,
    "d_max": 20,
}


LINEAR_PRIOR = {
    "n_min": 400,
    "n_max": 512,
    "d_min": 8,
    "d_max": 16,
    "test_frac": 0.15,
    "p_categorical": 0.3,
    "max_cardinality": 10,
    "p_active": 0.65,
    "p_missing": 0.05,
    "noise_level": 0.1,
    "device":torch.device("cpu")
}

CLS_DATASETS = {


    # 2-class

    # "banknote-authentication": 1462,
    # "diabetes": 37,
    # "breast-w": 15,
    # "ionosphere": 59,
    # "spambase": 44,
    # "credit-g": 31,
    # "kr-vs-kp": 3,
    # "qsar-biodeg": 1494,
    # "blood-transfusion-service-center": 1464,
    # "breast-cancer": 13,

    "blood-transfusion-service-center": 46913,
    "diabetes": 46921,
    "credit-g": 46918,
    "qsar-biodeg": 46952,
    "Fitness_Club": 46927,
    "Is-this-a-good-customer": 46938,
    "Marketing_Campaign": 46940,
    "hazelnut-spread-contaminant-detection": 46930,
    "seismic-bumps": 46956,
    "churn": 46915,
    "polish_companies_bankruptcy": 46950,
    "Bank_Customer_Churn": 46911,
    "heloc": 46932,
    "jmlr": 46979,
    "E-CommereShippingData": 46924,
    "online_shoppers_intention": 46947,
    "in_vehicle_coupon_recommendation": 46937,

    "breast-w": 15,
    "breast-cancer": 13,
    "ionosphere": 59,
    "spambase": 44,
    "kr-vs-kp": 3,

    "mushroom": 24,
    

    # 3-class
    "iris": 61,
    "balance-scale": 11,
    "cmc": 45052,
    "baseball": 185,

    # 4-class
    "car": 40975,
    "car_evaluation": 43921,

}



REG_DATASETS = {
    "kin8nm": 189,
    "elevators": 44009,
    "house_16H": 43997,
    "miamhouse_16Hi_housing": 43989,
    "house_sales": 44066,
    "Brazilian_houses": 44062,
    "diamonds": 42225,
    "abalone": 44956,
    "video_transcoding": 44974,
}

CLS_DATASETS_BI = {
    "blood-transfusion-service-center": 46913,
    "diabetes": 46921,
    "credit-g": 46918,
    "qsar-biodeg": 46952,
    "Fitness_Club": 46927,
    "Is-this-a-good-customer": 46938,
    "Marketing_Campaign": 46940,
    "hazelnut-spread-contaminant-detection": 46930,
    "seismic-bumps": 46956,
    "churn": 46915,
    "polish_companies_bankruptcy": 46950,
    "Bank_Customer_Churn": 46911,
    "heloc": 46932,
    "jmlr": 46979,
    "E-CommereShippingData": 46924,
    "online_shoppers_intention": 46947,
    "in_vehicle_coupon_recommendation": 46937,


    "breast-w": 15,
    "breast-cancer": 13,
    "ionosphere": 59,
    "spambase": 44,
    "kr-vs-kp": 3,

    "mushroom": 24,
}



REG_DATASETS_BI = {

    "QSAR_fish_toxicity": 46954,
    "concrete_compressive_strength": 46917,
    "healthcare_insurance_expenses": 46931,
    "airfoil_self_noise": 46904,
    "Another-Dataset-on-used-Fiat-500": 46907,
    "wine_quality": 46964,
    "miami_housing": 46942,
    "houses": 46934,
    "superconductivity": 46961,
    "Food_Delivery_Time": 46928,
    "physiochemical_protein": 46949,
    "diamonds": 46923
}