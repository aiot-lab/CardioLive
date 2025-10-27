from dataclasses import dataclass, field, fields, is_dataclass, asdict
from typing import List, Optional, Dict
from typing import get_origin, get_args
import toml
import rich
import click as ck
from loguru import logger
import os


@dataclass
class HardwareConfig:
    device: str = "cuda"

@dataclass
class ProcessVideoConfig:
    processing_method: List[str] = None
    face_detection: bool = True
    face_det_backend: str = "HC"
    face_det_freq: int = 30
    larger_box_coef: float = 1.5
    maximum_face: int = 1
    resize: int = 72
    augmentation: Optional[int] = None 
    quality: Optional[int] = 100
    fluc_fps: Optional[int] = 30
    
    # -1: no augmentation; 0: smooth face; 1: change_skin_color 2: adjust_brightness
    # 3: enhance contrast; 4. sharpen face None: random augmentation # 5. lower quality
    

@dataclass
class ProcessLabelConfig:
    processing_method: List[str] = None
    label_fps: int = 30
    label_bandpass: List[float] = None
    
@dataclass
class ProcessAudioConfig:
    processing_method: List[str] = field(default_factory=lambda: ["standardize"])
    audio_resample_fs: int = None
    audio_fs: int = None
    amplitude: float = 1.0

@dataclass
class ProcessConfig:
    do_process: bool = False
    multi_process: bool = False
    data_filter: bool = False
    chunk_num: int = 120
    overlap: bool = False
    window_length: int = 4
    window_step: int = 1
    video: ProcessVideoConfig = field(default_factory=ProcessVideoConfig)
    label: ProcessLabelConfig = field(default_factory=ProcessLabelConfig)
    audio: ProcessAudioConfig = field(default_factory=ProcessAudioConfig)

@dataclass
class DataConfig:
    data_name: Optional[str] = None
    root_path: Optional[str] = None
    cached_path: Optional[str] = None
    cached_folder: Optional[str] = None
    split: float = 0.8
    use_rppgtoolbox_loader: Optional[bool] = False
    input_mod: Optional[str] = None
    label_mod: Optional[List[str]] = None
    load_audio: Optional[bool] = False
    ava_idx: list = field(default_factory=lambda: [
        [28, 32, 33, 34, 35, 36, 37, 38, 39, 40, 44, 45, 46], 
        [54, 55, 56, 57, 58, 61, 62, 63, 64, 65]
    ])
    device_filter: Optional[List[str]] = None
    process: ProcessConfig = field(default_factory=ProcessConfig)
    mode: str = "train"
    
    

@dataclass
class TuneConfig:
    tune: bool = False
    tune_from: Optional[str] = field(default=None)

@dataclass
class LossWeightsConfig:
    alpha: float = 1.0
    gamma: float = 2.0
    focal_weight: float = 0.5
    similarity_weight: float = 0.5
    frequency_weight: float = 0.0
    dtw_weight: float = 0.0
    alpha_s: float = 0.5
    beta_s: float = 0.001
    exp_beta: float = 250000
    peak_loss_weight: float = 0.5
    
    

@dataclass
class TrainConfig:
    batch_size: int = 4
    optimizer: str = "AdamW"
    lr: float = 0.005
    video_lr: float = 0.005
    audio_lr: float = 0.005
    lr_scheduler: str = "OneCycleLR"
    momentum: float = 0.9
    weight_decay: float = 0.005
    warmup_epoch: int = 0
    lr_decay_rate: float = 0.1
    lr_steps: List[int] = field(default_factory=lambda: [50, 75, 90])
    start_epoch: int = 0
    num_epochs: int = 30
    use_curriculum_learning: bool = False
    weighted_loss_type: str = "exp" # exp, sigmoid, sigmoid_inv
    use_bandpass: bool = False
    epoch_thres: int = 20
    freeze_audio: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)

@dataclass
class ModelConfig:
    model_name: str = "tdn-dtf"
    num_class: Optional[int] = 120
    num_segments: int = 120
    modality: str = "RGB"
    arch: str = "resnet50"
    consensus_type: str = "avg"
    dropout: float = 0.5
    img_feature_dim: int = 72
    img_feature_channel: int = 3
    audio_feature_dim: int = 32000
    audio_fs: int = 8000
    use_mlp: bool = True
    use_dtf: bool = True
    use_fc: bool = True
    max_freq: int = 4
    time_embedding_dim: int = 64
    layers: List[int] = field(default_factory=lambda: [2, 2, 2, 2])
    planes: List[int] = field(default_factory=lambda: [16, 32, 64, 128])
    min_low_hz: float = 0.4
    min_band_hz: float = 1.0
    N_filt: List[int] = field(default_factory=lambda: [160, 120, 120])
    len_filt: List[int] = field(default_factory=lambda: [251, 5, 5])
    len_max_pool: List[int] = field(default_factory=lambda: [5, 7, 5])
    use_tse: bool = True
    frame_depth: int = 10 # TSCAN
    cardio_video_version: str = "v1"

    hidden_size: int = 128
    num_layers: int = 2
    



@dataclass
class ValidConfig:
    batch_size: int = 4
    early_stopping_patience: int = 5
    eval_freq: int = 3
    data: DataConfig = field(default_factory=DataConfig)
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)

@dataclass
class TestConfig:
    batch_size: int = 4
    metrics: List[str] = field(default_factory=lambda: ["mae", "rmse"])
    ckpt_path: Optional[str] = None
    data: DataConfig = field(default_factory=DataConfig)

@dataclass
class Config:
    seed: int = 3407
    mode: str = "train-test"
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    log_root: Optional[str] = "logs"
    exp_folder: str = None
    exp_name: str = None
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    valid: ValidConfig = field(default_factory=ValidConfig)
    test: TestConfig = field(default_factory=TestConfig)


def merge_missing_keys(source_config, target_config, target_cfg_class=None):
    """
    Recursively merges missing keys from source configuration into the target configuration.
    This function is specifically designed for merging DataConfig instances.
    """
    if not is_dataclass(target_config):
        target_config = target_cfg_class()
    if not (is_dataclass(source_config)):
        logger.error("source_config must be dataclasses.")
        return

    for field_info in fields(source_config):
        source_field_value = getattr(source_config, field_info.name)

        # Check if the target has this field; if not or if it's None, update from source
        if hasattr(target_config, field_info.name):
            target_field_value = getattr(target_config, field_info.name)
            
            # If the field is a dataclass, recurse
            if is_dataclass(source_field_value) and is_dataclass(target_field_value):
                merge_missing_keys(source_field_value, target_field_value)
            elif target_field_value is None and source_field_value is not None:
                setattr(target_config, field_info.name, source_field_value)
        else:
            # If the field is missing in the target, set it to the source's value
            setattr(target_config, field_info.name, source_field_value)
    return target_config

def construct_dataclass(cls, data):
    """
    Recursively construct dataclass instances from nested dictionaries,
    tailored for the specific structure of configuration dataclasses.
    """
    if is_dataclass(cls) and isinstance(data, dict):
        # Collect field types from the dataclass definition.
        field_types = {f.name: f.type for f in fields(cls)}
        # Prepare constructor arguments by recursively constructing nested dataclasses.
        constructor_args = {}
        for k, v in data.items():
            if k in field_types:
                # If the field is itself a dataclass, recurse into it.
                if is_dataclass(field_types[k]):
                    constructor_args[k] = construct_dataclass(field_types[k], v)
                else:
                    constructor_args[k] = v
        return cls(**constructor_args)
    return data

def dataclass_to_dict(obj):
    if is_dataclass(obj):
        result = {}
        for (key, value) in asdict(obj).items():
            if is_dataclass(value):
                result[key] = dataclass_to_dict(value)
            elif isinstance(value, list):
                result[key] = [dataclass_to_dict(item) if is_dataclass(item) else item for item in value]
            else:
                result[key] = value
        return result
    elif isinstance(obj, list):
        return [dataclass_to_dict(item) if is_dataclass(item) else item for item in obj]
    else:
        return obj


def load_config_from_toml(file_path: str, config_cls: type) -> Config:
    logger.info(f"Loading configuration from {file_path}")
    with open(file_path, 'r') as toml_file:
        data = toml.load(toml_file)
    return construct_dataclass(config_cls, data)

def validate_config(config: Config):
    """
    Validate the configuration.
    """
    assert hasattr(config, "train")
    assert hasattr(config, "valid")
    assert hasattr(config, "test")
    assert hasattr(config, "model")
    assert hasattr(config, "hardware")
    
    # if hasattr(config.model, "num_class") and hasattr(config.model, "num_segments"):
    #     assert config.model.num_class == config.model.num_segments
    # else:
    #     if hasattr(config.model, "num_segments"):
    #         config.model.num_class = config.model.num_segments
    #     else:
    #         raise ValueError("num_segments must be specified in the model configuration.")
    
    if hasattr(config.model, "img_feature_dim"):
        if hasattr(config.train.data.process, "video") and hasattr(config.train.data.process.video, "resize"):
            assert config.model.img_feature_dim == config.train.data.process.video.resize
        else:
            setattr(config.train.data.process.video, "resize", config.model.img_feature_dim)
    

@ck.command()
@ck.option("--config_path", "-c", help="Path to the configuration file.", required=True, type=str)
@ck.option("--generate", "-g", help="Generate configuration file.", required=False, is_flag=True)
@ck.option("--cmd_args", "-a", help="Command line arguments.", required=False, is_flag=True)
@ck.option("--mode", "-m", help="Mode of operation.", required=False, type=str, default="train-test")
@ck.option("--seed", "-s", help="Random seed.", required=False, type=int, default=3407)
@ck.option("--device", "-d", help="Device to use.", required=False, type=str, default="cuda")
@ck.option("--dropout", "-do", help="Dropout rate.", required=False, type=float, default=0.5)
@ck.option("--batch_size", "-bs", help="Batch size.", required=False, type=int, default=4)
@ck.option("--num_epochs", "-ne", help="Number of epochs.", required=False, type=int, default=30)
@ck.option("--lr", "-lr", help="Learning rate.", required=False, type=float, default=0.005)
def get_config(**options) -> Config:
    global cfg
    if not options["generate"]:
        cfg = load_config_from_toml(options["config_path"], Config)
    else:
        cfg = Config()
    
    if options["cmd_args"]:
        for k, v in options.items():
            if k in ["mode", "seed", "device"]:
                setattr(cfg, k, v)
            elif k in ["dropout"]:
                setattr(cfg.model, k, v)
            elif k in ["batch_size", "num_epochs", "lr"]:
                setattr(cfg.train, k, v)
    validate_config(cfg)
    cfg.valid.data = merge_missing_keys(cfg.train.data, cfg.valid.data, target_cfg_class=DataConfig)
    cfg.test.data = merge_missing_keys(cfg.train.data, cfg.test.data, target_cfg_class=DataConfig)
    
    if options["generate"]:
        config_name_list = [
            f"{cfg.model.model_name}",
            f"{cfg.train.data.data_name}",
            f"{cfg.train.data.split}"
            f"{cfg.valid.data.data_name}",
            f"{cfg.valid.data.split}",
            f"{cfg.test.data.data_name}",
            f"{cfg.test.data.split}"
        ]
        config_name = "_".join(config_name_list)
        cfg_path = f"{config_name}.toml"
        rich.print(f"Generating configuration file at {cfg_path}")
        config_dict = dataclass_to_dict(cfg)
        with open(cfg_path, 'w') as toml_file:
            toml.dump(config_dict, toml_file)
    rich.print(cfg)
    return cfg

    
if __name__ == "__main__":
    # get_config()
    cfg : Config = get_config(standalone_mode=False)
    rich.print(f"Configuration: {cfg}")
    
    


