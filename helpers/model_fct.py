import model
from configs.config import Config
import torch
import os
from loguru import logger

def load_pretrained_dict(cfg: Config):
    tune_path = cfg.train.tune.tune_from
    assert os.path.exists(tune_path), f"Pretrained model {tune_path} does not exist"
    
    pretrained_state_dict = torch.load(tune_path, map_location=cfg.hardware.device)
    excluded_layers = ['fc', 'fc2', "attention_fc", "linear_1", "linear_2"] # exclude fully connected layers
    filtered_state_dict = {k: v for k, v in pretrained_state_dict.items() if not any(layer in k for layer in excluded_layers)}
    return filtered_state_dict
    

def get_model(cfg: Config):
    model_name = cfg.model.model_name
    
    if model_name == "cardionet":
        from model.cardionet import Cardionet
        return Cardionet(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            video_input_size=(cfg.model.img_feature_dim, cfg.model.img_feature_dim, cfg.model.img_feature_channel),
            N_filt=cfg.model.N_filt,
            len_filt=cfg.model.len_filt,
            len_max_pool=cfg.model.len_max_pool,
            min_low_hz=cfg.model.min_low_hz,
            min_band_hz=cfg.model.min_band_hz,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            use_tse=cfg.model.use_tse,
            time_embedding_dim=cfg.model.time_embedding_dim,
            max_freq=cfg.model.max_freq,
            audio_input_dim=cfg.model.audio_feature_dim,
            audio_fps=cfg.model.audio_fs,
            cardio_video_version=cfg.model.cardio_video_version,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardionet_v2":
        from model.cardionet_v2 import Cardionet
        return Cardionet(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            video_input_size=(cfg.model.img_feature_dim, cfg.model.img_feature_dim, cfg.model.img_feature_channel),
            N_filt=cfg.model.N_filt,
            len_filt=cfg.model.len_filt,
            len_max_pool=cfg.model.len_max_pool,
            min_low_hz=cfg.model.min_low_hz,
            min_band_hz=cfg.model.min_band_hz,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            use_tse=cfg.model.use_tse,
            time_embedding_dim=cfg.model.time_embedding_dim,
            max_freq=cfg.model.max_freq,
            audio_input_dim=cfg.model.audio_feature_dim,
            audio_fps=cfg.model.audio_fs,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardionet_v21":
        from model.cardionet_v21 import Cardionet
        return Cardionet(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            video_input_size=(cfg.model.img_feature_dim, cfg.model.img_feature_dim, cfg.model.img_feature_channel),
            N_filt=cfg.model.N_filt,
            len_filt=cfg.model.len_filt,
            len_max_pool=cfg.model.len_max_pool,
            min_low_hz=cfg.model.min_low_hz,
            min_band_hz=cfg.model.min_band_hz,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            use_tse=cfg.model.use_tse,
            time_embedding_dim=cfg.model.time_embedding_dim,
            max_freq=cfg.model.max_freq,
            audio_input_dim=cfg.model.audio_feature_dim,
            audio_fps=cfg.model.audio_fs,
            use_dtf=cfg.model.use_dtf,
        )
    elif model_name == "cardionet_v3":
        from model.cardionet_v3 import Cardionet
        return Cardionet(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            video_input_size=(cfg.model.img_feature_dim, cfg.model.img_feature_dim, cfg.model.img_feature_channel),
            N_filt=cfg.model.N_filt,
            len_filt=cfg.model.len_filt,
            len_max_pool=cfg.model.len_max_pool,
            min_low_hz=cfg.model.min_low_hz,
            min_band_hz=cfg.model.min_band_hz,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            use_tse=cfg.model.use_tse,
            time_embedding_dim=cfg.model.time_embedding_dim,
            max_freq=cfg.model.max_freq,
            audio_input_dim=cfg.model.audio_feature_dim,
            audio_fps=cfg.model.audio_fs,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardionet_v4":
        from model.cardionet_v4 import Cardionet
        return Cardionet(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            video_input_size=(cfg.model.img_feature_dim, cfg.model.img_feature_dim, cfg.model.img_feature_channel),
            N_filt=cfg.model.N_filt,
            len_filt=cfg.model.len_filt,
            len_max_pool=cfg.model.len_max_pool,
            min_low_hz=cfg.model.min_low_hz,
            min_band_hz=cfg.model.min_band_hz,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            use_tse=cfg.model.use_tse,
            time_embedding_dim=cfg.model.time_embedding_dim,
            max_freq=cfg.model.max_freq,
            audio_input_dim=cfg.model.audio_feature_dim,
            audio_fps=cfg.model.audio_fs,
            use_dtf=cfg.model.use_dtf,
        )
        
    elif model_name == "cardiovideo_v4":
        from model.cardio_video_v4 import CardioVideo_V4, D3DTFBottleneck
        return CardioVideo_V4(
            num_segments=cfg.model.num_segments,
            block=D3DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )   
    elif model_name == "cardiovideo_v41":
        from model.cardio_video_v41 import CardioVideo_V4, D3DTFBottleneck
        return CardioVideo_V4(
            num_segments=cfg.model.num_segments,
            block=D3DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )     
    
    elif model_name == "cardiovideo_v5":
        from model.cardio_video_v5 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardiovideo_v51":
        from model.cardio_video_v51 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardiovideo_v52":
        from model.cardio_video_v52 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
        )
    
    elif model_name == "cardiovideo_v53":
        from model.cardio_video_v53 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardiovideo_v54":
        from model.cardio_video_v54 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardiovideo_v55":
        from model.cardio_video_v55 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False, 
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardiovideo_v56" or model_name == "cardiovideo_v61":
        from model.cardio_video_v56 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )
        
    elif model_name == "cardiovideo_v57" or model_name == "cardiovideo_v62":
        from model.cardio_video_v57 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardiovideo_v63":
        from model.cardio_video_v63 import CardioVideo_V5, D2DTFBottleneck
        return CardioVideo_V5(
            num_segments=cfg.model.num_segments,
            num_classes=cfg.model.num_class,
            block=D2DTFBottleneck,
            layers=cfg.model.layers,
            in_planes=cfg.model.planes,
            dropout=cfg.model.dropout,
            encoder_only=False,
            use_dtf=cfg.model.use_dtf,
        )
    
    elif model_name == "cardioaudio_v2":
        from model.cardio_audio_v2 import CardioSinc
        return CardioSinc(
            num_classes=cfg.model.num_class,
            input_dim=cfg.model.audio_feature_dim,
            fs=cfg.model.audio_fs,
        )
    
    
    elif model_name.startswith("cardioaudio_v3"):
        from model.cardio_audio_v3 import CardioSinc
        return CardioSinc(
            num_classes=cfg.model.num_class,
            input_dim=cfg.model.audio_feature_dim,
            fs=cfg.model.audio_fs,
        )
    
    elif model_name == "cardioaudio_v4":
        from model.cardio_audio_v4 import CardioAudio
        return CardioAudio(
            num_classes=cfg.model.num_class,
            encoder_only=False,
        )
            
    elif model_name == "lstmaudio":
        from model.lstm import SimpleLSTM
        return SimpleLSTM(
            input_size=cfg.model.audio_feature_dim,
            hidden_size=cfg.model.hidden_size,
            num_layers=cfg.model.num_layers,
            num_classes=cfg.model.num_class,
            dropout=cfg.model.dropout,
        )
    # elif model_name == "EfficientPhys":
    #     from baseline.rPPG_Toolbox.neural_methods.model.EfficientPhys import EfficientPhys
    #     return EfficientPhys(
    #         frame_depth=cfg.model.frame_depth, img_size=72
    #     )
    elif model_name == "DeepPhys":
        from baseline.rPPG_Toolbox.neural_methods.model.DeepPhys import DeepPhys
        return DeepPhys(img_size=72)
    elif model_name == "tscan":
        from baseline.rPPG_Toolbox.neural_methods.model.TS_CAN import TSCAN
        return TSCAN(frame_depth=cfg.model.frame_depth, img_size=72)
    elif model_name == "PhysNet":
        from baseline.RhythmFormer.neural_methods.model.PhysNet import PhysNet_padding_Encoder_Decoder_MAX
        return PhysNet_padding_Encoder_Decoder_MAX(frames=120)
    elif model_name == "RhythmFormer":
        from baseline.RhythmFormer.neural_methods.model.RhythmFormer import RhythmFormer
        return RhythmFormer()
    elif model_name == "PhysFormer":
        from baseline.RhythmFormer.neural_methods.model.PhysFormer import ViT_ST_ST_Compact3_TDC_gra_sharp
        return ViT_ST_ST_Compact3_TDC_gra_sharp(image_size=(120,72,72),patches=(4,4,4),frame=120, ff_dim=144, num_heads=4, num_layers=12, dim=96, dropout_rate=0.1, theta=0.7)
    elif model_name == "EfficientPhys":
        from baseline.RhythmFormer.neural_methods.model.EfficientPhys import EfficientPhys
        return EfficientPhys(img_size=72)
    else:
        raise ValueError(f"Model {model_name} is not supported")

def get_loss_fn(cfg: Config):
    model_name = cfg.model.model_name
    if model_name == "cardionet" \
        or model_name.startswith("cardionet_v2") or model_name.startswith("cardionet_v4") \
        or model_name == "cardiovideo_v4" or model_name == "cardiovideo_v41" or model_name.startswith("cardiovideo_v5") \
        or model_name == "cardioaudio_v2" or model_name.startswith("cardioaudio_v3") or model_name == "cardioaudio_v4":
        from evaluate.loss import CombinedFocalSimilarityFrequencyLoss
        return CombinedFocalSimilarityFrequencyLoss(
            alpha=cfg.train.loss_weights.alpha, 
            gamma=cfg.train.loss_weights.gamma, 
            focal_weight=cfg.train.loss_weights.focal_weight,
            similarity_weight=cfg.train.loss_weights.similarity_weight, 
            frequency_weight=cfg.train.loss_weights.frequency_weight,
            use_bandpass=cfg.train.use_bandpass,
        ).to(cfg.hardware.device)
    elif model_name.startswith("cardiovideo_v6") or model_name.startswith("cardionet_v3") :
        from evaluate.loss import CombinedRPeakFocalSimilarityFrequencyLoss
        return CombinedRPeakFocalSimilarityFrequencyLoss(
            alpha=cfg.train.loss_weights.alpha, 
            gamma=cfg.train.loss_weights.gamma, 
            focal_weight=cfg.train.loss_weights.focal_weight,
            similarity_weight=cfg.train.loss_weights.similarity_weight, 
            frequency_weight=cfg.train.loss_weights.frequency_weight,
            peak_loss_weight=cfg.train.loss_weights.peak_loss_weight,
            fs=cfg.train.data.process.label.label_fps,
        ).to(cfg.hardware.device)
    elif model_name == "EfficientPhys" or model_name == "DeepPhys" or model_name == "tscan" or model_name == "lstmaudio":
        import torch
        return torch.nn.MSELoss().to(cfg.hardware.device)
    elif model_name == "RhythmFormer":
        from evaluate.loss import RhythmFormer_Loss
        return RhythmFormer_Loss().to(cfg.hardware.device)
    elif model_name == "PhysFormer":
        from evaluate.loss import PhysFormer_Loss
        return PhysFormer_Loss().to(cfg.hardware.device)
    elif model_name == "PhysNet":
        from evaluate.loss import Neg_Pearson
        return Neg_Pearson().to(cfg.hardware.device)
    else:
        raise ValueError(f"Model {model_name} is not supported")

def get_optimizer_cardionet(cfg:Config, model, use_sep_optim=False):
    optimizer, audio_optimizer, video_optimizer, fusion_optimizer = None, None, None, None 
    if not use_sep_optim:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
        # logger.info("Using AdamW optimizer")
        # optimizer = torch.optim.SGD(
        #     filter(lambda p: p.requires_grad, model.parameters()),
        #     lr=cfg.train.lr,
        #     weight_decay=cfg.train.weight_decay,
        #     momentum=0.9,
        # )
    else:
        if not cfg.train.freeze_audio:
            audio_optimizer = torch.optim.RMSprop(
                filter(lambda p: p.requires_grad, model.audio_params),
                lr=cfg.train.audio_lr,
                alpha=0.99,
            )
        else:
            audio_optimizer = None

        video_optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.video_params),
            lr=cfg.train.video_lr,
            weight_decay=cfg.train.weight_decay,
        )

        fusion_optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.fusion_params),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
    return optimizer, audio_optimizer, video_optimizer, fusion_optimizer
    
def get_scheduler_cardionet(cfg:Config, optimizer, steps_per_epoch, 
                            use_sep_optim=False, audio_optimizer=None,
                            video_optimizer=None, fusion_optimizer=None):
    scheduler, audio_scheduler, video_scheduler, fusion_scheduler = None, None, None, None
    if cfg.train.lr_scheduler == "OneCycleLR":
        if not use_sep_optim:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                            optimizer, 
                            max_lr=cfg.train.lr, 
                            epochs=cfg.train.num_epochs, 
                            steps_per_epoch=steps_per_epoch)
        else:
            if not cfg.train.freeze_audio:
                audio_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                                audio_optimizer,
                                max_lr=cfg.train.audio_lr,
                                epochs=cfg.train.num_epochs,
                                steps_per_epoch=steps_per_epoch)
            else:
                audio_scheduler = None
                video_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                                video_optimizer,
                                max_lr=cfg.train.video_lr,
                                epochs=cfg.train.num_epochs,
                                steps_per_epoch=steps_per_epoch)
                fusion_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                                fusion_optimizer,
                                max_lr=cfg.train.lr,
                                epochs=cfg.train.num_epochs,
                                steps_per_epoch=steps_per_epoch)
    elif cfg.train.lr_scheduler == "MultiStepLR":
        if not use_sep_optim:
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
               optimizer,
                milestones=cfg.train.lr_steps,
                gamma=cfg.train.lr_decay_rate,
            )
        else:
            if not cfg.train.freeze_audio:
                audio_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                    audio_optimizer,
                    milestones=cfg.train.lr_steps,
                    gamma=cfg.train.lr_decay_rate,
                )
            else:
                audio_scheduler = None
                video_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                    video_optimizer,
                    milestones=cfg.train.lr_steps,
                    gamma=cfg.train.lr_decay_rate,
                )
                fusion_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                    fusion_optimizer,
                    milestones=cfg.train.lr_steps,
                    gamma=cfg.train.lr_decay_rate,
                )
    return scheduler, audio_scheduler, video_scheduler, fusion_scheduler