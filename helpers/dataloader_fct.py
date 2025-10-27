from dataloader import vah_v2, PURE, UBFCrPPG, MMPD
from configs.config import Config
from loguru import logger

def get_dataset(data_name, **kwargs):
    if data_name == "vah":
        return vah_v2.VAH_V2(**kwargs)
    elif data_name == "pure":
        return PURE.PURE(**kwargs)
    elif data_name == "ubfcrppg":
        return UBFCrPPG.UBFCrPPG(**kwargs)
    # Add more datasets here
    elif data_name == "MMPD":
        return MMPD.MMPD(**kwargs)
    else:
        raise ValueError(f"Unknown dataset: {data_name}")

def get_dataset_args(cfg_dict, mode:str="train"):
    data_name = cfg_dict[mode].data.data_name
    logger.debug(f"Data name: {data_name}")
    if data_name == "vah":
        if mode == "train":
            split_begin, split_end = 0.0, cfg_dict[mode].data.split
        elif mode == "valid":
            split_begin, split_end = cfg_dict["train"].data.split, cfg_dict["train"].data.split + cfg_dict["valid"].data.split
        elif mode == "test":
            split_begin, split_end = 0.0, 1.0
        return {
            "data_root": cfg_dict[mode].data.root_path,
            "cache_root": cfg_dict[mode].data.cached_path,
            "face_det_freq": cfg_dict[mode].data.process.video.face_det_freq,
            "face_det_backend": cfg_dict[mode].data.process.video.face_det_backend,
            "label_fps": cfg_dict[mode].data.process.label.label_fps,
            "audio_resample_fs": cfg_dict[mode].data.process.audio.audio_resample_fs,
            "split_begin": split_begin,
            "split_end": split_end,
            "ava_idx": cfg_dict[mode].data.ava_idx,
            "window_length": cfg_dict[mode].data.process.window_length,
            "window_step": cfg_dict[mode].data.process.window_step,
            "img_feature_input": cfg_dict[mode].data.process.video.resize,
            "do_preprocess": cfg_dict[mode].data.process.do_process,
            "device_filter": cfg_dict[mode].data.device_filter,
            "label_bandpass": cfg_dict[mode].data.process.label.label_bandpass,
            "load_audio": cfg_dict[mode].data.load_audio,
            "video_preprocess_method": cfg_dict[mode].data.process.video.processing_method,
            "label_preprocess_method": cfg_dict[mode].data.process.label.processing_method,
            "cache_folder": cfg_dict[mode].data.cached_folder,
            "audio_amplitude": cfg_dict[mode].data.process.audio.amplitude,
            "video_augmentation": cfg_dict[mode].data.process.video.augmentation,
            "video_quality": cfg_dict[mode].data.process.video.quality,
            "fluc_fps": cfg_dict[mode].data.process.video.fluc_fps,
        }
    elif data_name == "pure":
        train_test_mode = "train" if mode == "train" else "test"
        return {
            "input_mod": cfg_dict[mode].data.input_mod,
            "root_dir": cfg_dict[mode].data.root_path,
            "pre_load": cfg_dict[mode].data.process.do_process,
            "train_ratio": cfg_dict["train"].data.split,
            "cache_root": cfg_dict[mode].data.cached_path,
            "chunk_num": cfg_dict[mode].data.process.chunk_num,
            "face_detection": cfg_dict[mode].data.process.video.face_detection,
            "face_det_freq": cfg_dict[mode].data.process.video.face_det_freq,
            "backend": cfg_dict[mode].data.process.video.face_det_backend,
            "data_process_method": cfg_dict[mode].data.process.video.processing_method,
            "label_process_method": cfg_dict[mode].data.process.label.processing_method,
            "multi_process": cfg_dict[mode].data.process.multi_process,
            "train_test": train_test_mode,
            "train_ratio": cfg_dict[mode].data.split if mode == "train" else 1 - cfg_dict[mode].data.split,
        }
    ####check
    elif data_name == "ubfcrppg":
        train_test_mode = "train" if mode == "train" else "test"
        return {
            "input_mod": cfg_dict[mode].data.input_mod,
            "root_dir": cfg_dict[mode].data.root_path,
            "pre_load": cfg_dict[mode].data.process.do_process,
            "train_ratio": cfg_dict["train"].data.split,
            "cache_root": cfg_dict[mode].data.cached_path,
            "chunk_num": cfg_dict[mode].data.process.chunk_num,
            "face_detection": cfg_dict[mode].data.process.video.face_detection,
            "face_det_freq": cfg_dict[mode].data.process.video.face_det_freq,
            "backend": cfg_dict[mode].data.process.video.face_det_backend,
            "data_process_method": cfg_dict[mode].data.process.video.processing_method,
            "label_process_method": cfg_dict[mode].data.process.label.processing_method,
            "multi_process": cfg_dict[mode].data.process.multi_process,
            "train_test": train_test_mode,
        }
    elif data_name == "MMPD":
        train_test_mode = "train" if mode == "train" else "test"
        return {
            "input_mod": cfg_dict[mode].data.input_mod,
            "root_dir": cfg_dict[mode].data.root_path,
            "pre_load": cfg_dict[mode].data.process.do_process,
            "train_ratio": cfg_dict["train"].data.split,
            "cache_root": cfg_dict[mode].data.cached_path,
            "chunk_num": cfg_dict[mode].data.process.chunk_num,
            "face_detection": cfg_dict[mode].data.process.video.face_detection,
            "face_det_freq": cfg_dict[mode].data.process.video.face_det_freq,
            "backend": cfg_dict[mode].data.process.video.face_det_backend,
            "data_process_method": cfg_dict[mode].data.process.video.processing_method,
            "label_process_method": cfg_dict[mode].data.process.label.processing_method,
            "multi_process": cfg_dict[mode].data.process.multi_process,
            "train_test": train_test_mode,
            "data_filter": cfg_dict[mode].data.process.data_filter
        }
    else:
        raise ValueError(f"Unknown dataset: {data_name}")