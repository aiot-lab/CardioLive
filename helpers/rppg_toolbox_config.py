class ConfigPreprocess:
    CROP_FACE = {
        "DO_CROP_FACE": True,
        "BACKEND": "HC",
        "USE_LARGE_FACE_BOX": True,
        "LARGE_BOX_COEF": 1.5,
        "DETECTION": {
            "DO_DYNAMIC_DETECTION": False,
            "DYNAMIC_DETECTION_FREQUENCY": 30,
            "USE_MEDIAN_FACE_BOX": False
        }
    }
    RESIZE = {
        "W": 72,
        "H": 72
    }
    DATA_TYPE = ['DiffNormalized','Standardized']
    DATA_AUG = ['None'] 
    LABEL_TYPE = "DiffNormalized"
    DO_CHUNK = True
    CHUNK_LENGTH = 120
    USE_PSUEDO_PPG_LABEL = False
    FS = 30