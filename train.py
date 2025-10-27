import os
import os.path as osp
import random
import sys
import time
import warnings

import numpy as np
import rich
import torch

# Suppress specific warnings
warnings.filterwarnings("ignore", message="Possible clipped samples in output", category=UserWarning)
warnings.filterwarnings("ignore", module="pyloudnorm")
import torch.nn as nn
import torch.nn.functional as F
from configs.config import Config, get_config
from helpers import utils
from helpers.dataloader_fct import get_dataset, get_dataset_args
from helpers.model_fct import get_loss_fn, get_model, load_pretrained_dict
from loguru import logger
from matplotlib import pyplot as plt
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
from torchinfo import summary
from tqdm import tqdm
from trainer.lstmaudio_trainer import LSTMTrainer

# Set up logger
logger.remove()
logger.add(sys.stdout, level="INFO")

# NOTE: To complete wandb integration, trainers need to be updated to use the unified_logger
# instead of tf_writer. The UnifiedLogger class provides the same interface as tf_writer
# but logs to both TensorBoard and wandb simultaneously.
# 
# Example changes needed in trainer files:
# 1. Change tf_writer parameter to unified_logger in __init__
# 2. Replace self.tf_writer with self.unified_logger throughout the file
# 3. The unified_logger provides the same methods:
#    - add_scalar(), add_figure(), add_images(), add_histogram(), etc.

def load_config():
    cfg: Config = get_config(standalone_mode=False)
    cfg_dict = cfg.__dict__
    logger.info(f"Using device: {cfg.hardware.device}")
    utils.set_seed(cfg.seed)
    logger.info(f"Using seed {cfg.seed}")
    return cfg, cfg_dict


def load_dataset(cfg):
    train_loader, val_loader, test_loader = None, None, None
    cfg_dict = cfg.__dict__
    print(cfg_dict["train"])
    train_dataset_kwargs = get_dataset_args(cfg_dict=cfg_dict, mode="train")
    val_dataset_kwargs = get_dataset_args(cfg_dict=cfg_dict, mode="valid")
    test_dataset_kwargs = get_dataset_args(cfg_dict=cfg_dict, mode="test")
    
    logger.debug(f"Train dataset kwargs: {train_dataset_kwargs}")

    train_dataset = get_dataset(cfg.train.data.data_name, **train_dataset_kwargs)
    val_dataset = get_dataset(cfg.valid.data.data_name, **val_dataset_kwargs)
    test_dataset = get_dataset(cfg.test.data.data_name, **test_dataset_kwargs)

    logger.info(f"# of training samples: {len(train_dataset)}")
    logger.info(f"# of validation samples: {len(val_dataset)}")
    # logger.info(f"# of test samples: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, 
                            batch_size=cfg.train.batch_size, 
                            shuffle=True, 
                            drop_last=True,)####TODO: shuffle=True
    val_loader = DataLoader(val_dataset,
                            batch_size=cfg.valid.batch_size,
                            shuffle=False,
                            drop_last=True)
    test_loader = DataLoader(test_dataset,
                            batch_size=cfg.test.batch_size,
                            shuffle=False,
                            drop_last=True)
    return train_loader, val_loader, test_loader



def load_model(cfg):
    model = get_model(cfg)
    if cfg.train.tune.tune: # tune from a pre-trained model
        filtered_state_dict = load_pretrained_dict(cfg)
        model_name = cfg.model.model_name
        if model_name.startswith("cardionet"):
            model.load_video_weights(filtered_state_dict)
        elif model_name.startswith("cardiovideo"):
            model.load_state_dict(filtered_state_dict, strict=False)
        else:
            logger.warning("No weights loaded")
    return model

def load_tf_logger(log_dir, criterion, optimizer, scheduler):
    os.makedirs(log_dir, exist_ok=True)
    now_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime(time.time()))
    idx = utils.get_idx(log_dir)
    exp_name_components = [
        str(idx),
        now_time,
        criterion.__class__.__name__,
        optimizer.__class__.__name__,
        scheduler.__class__.__name__,
    ]
    exp_name = "_".join(exp_name_components)
    exp_folder = osp.join(log_dir, exp_name)
    os.makedirs(exp_folder, exist_ok=True)
    logger.info(f"Experiment idx: {idx}")
    tf_writer = SummaryWriter(exp_folder, flush_secs=10)
    return tf_writer, exp_folder, exp_name

def load_unified_logger(cfg, tf_writer, exp_name, model=None):
    """Initialize the unified logger for both TensorBoard and wandb"""
    # Prepare wandb config
    wandb_config = {
        "model_name": cfg.model.model_name,
        "dataset": cfg.train.data.data_name,
        "learning_rate": cfg.train.lr,
        "batch_size": cfg.train.batch_size,
        "num_epochs": cfg.train.num_epochs,
        "weight_decay": cfg.train.weight_decay,
        "seed": cfg.seed,
    }
    
    # Add more config details if available
    if hasattr(cfg.train, 'loss_weights'):
        wandb_config.update({
            "focal_weight": cfg.train.loss_weights.focal_weight,
            "similarity_weight": cfg.train.loss_weights.similarity_weight,
            "frequency_weight": cfg.train.loss_weights.frequency_weight,
            "alpha": cfg.train.loss_weights.alpha,
            "gamma": cfg.train.loss_weights.gamma,
        })
    
    # Initialize unified logger
    unified_logger = utils.UnifiedLogger(
        tf_writer=tf_writer,
        use_wandb=getattr(cfg, 'use_wandb', True),  # Enable wandb by default, can be disabled in config
        wandb_project=getattr(cfg, 'wandb_project', 'va-vital-experiments'),
        wandb_config=wandb_config,
        wandb_name=exp_name
    )
    
    # Log model architecture to wandb if model is provided
    if model is not None:
        unified_logger.log_model(model)
        unified_logger.log_config(cfg)
    
    return unified_logger

def main():
    # 0. Load config
    cfg, cfg_dict = load_config()
    
    # 1. Load dataset
    train_loader, val_loader, test_loader = load_dataset(cfg)

    # 2. Load model
    model = load_model(cfg)
    model = model.to(cfg.hardware.device)
    
    
    
    # 3. Define loss function and optimizer
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=cfg.train.lr, 
        epochs=cfg.train.num_epochs, 
        steps_per_epoch=len(train_loader)
    )
    criterion = get_loss_fn(cfg)
    early_stopping = utils.EarlyStopping(patience=cfg.valid.early_stopping_patience)
    logger.info(f"Optimizer: {optimizer.__class__.__name__}")
    logger.info(f"Scheduler: {scheduler.__class__.__name__}")
    logger.info(f"Criterion: {criterion.__class__.__name__}")    
    
    log_dir = os.path.join(cfg.log_root, f"{cfg.model.model_name}_{cfg.train.data.data_name}")
    tf_writer, exp_folder, exp_name = load_tf_logger(log_dir, criterion, optimizer, scheduler)
    cfg.exp_folder = exp_folder
    
    # Initialize unified logger (TensorBoard + wandb)
    unified_logger = load_unified_logger(cfg, tf_writer, exp_name, model)
    logger.info(f"Experiment folder: {exp_folder}")
    logger.info(f"Experiment name: {exp_name}")
    trainer = None
    
    if cfg.model.model_name == "cardionet" or cfg.model.model_name.startswith("cardionet_v2"):
        from trainer.cardionet_trainer import CardioNetTrainer
        trainer = CardioNetTrainer(model, cfg, unified_logger, train_loader, val_loader, 
                                   enable_audio=cfg.train.data.load_audio, enable_video=True, early_stopping=early_stopping,
                                   label_fps=cfg.train.data.process.label.label_fps,
                                   total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name.startswith("cardionet_v3") or cfg.model.model_name.startswith("cardionet_v4"):
        from trainer.cardionet_trainer_v2 import CardioNetTrainer
        trainer = CardioNetTrainer(model, cfg, unified_logger, train_loader, val_loader, test_loader=test_loader,
                                   enable_audio=cfg.train.data.load_audio, enable_video=True, early_stopping=early_stopping,
                                   label_fps=cfg.train.data.process.label.label_fps,
                                   total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name == "cardiovideo_v4" \
        or cfg.model.model_name == "cardiovideo_v41" \
            or cfg.model.model_name.startswith("cardiovideo_v5"):
        from trainer.cardiovideov4_trainer import CardioVideoV4Trainer
        trainer = CardioVideoV4Trainer(model, cfg, unified_logger, train_loader, val_loader,
                                        label_fps=cfg.train.data.process.label.label_fps,
                                        early_stopping=early_stopping,
                                        total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name.startswith("cardiovideo_v6"):
        from trainer.cardiovideov6_trainer import CardioVideoV6Trainer
        trainer = CardioVideoV6Trainer(model, cfg, unified_logger, train_loader, val_loader,
                                       test_loader=test_loader,
                                        label_fps=cfg.train.data.process.label.label_fps,
                                        early_stopping=early_stopping,
                                        total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name.startswith("cardioaudio_v2") \
        or cfg.model.model_name.startswith("cardioaudio_v3") \
            or cfg.model.model_name.startswith("cardioaudio_v4"):
        from trainer.cardioaudio_trainer import CardioAudioTrainer
        trainer = CardioAudioTrainer(model, cfg, unified_logger, train_loader, val_loader,
                                        label_fps=cfg.train.data.process.label.label_fps,
                                        early_stopping=early_stopping,
                                        total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name == "lstmaudio":
        from trainer.lstmaudio_trainer import LSTMTrainer
        trainer = LSTMTrainer(model, cfg, unified_logger, train_loader, val_loader, 
                              label_fps=cfg.train.data.process.label.label_fps,
                              total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name == "DeepPhys":
        from trainer.deepphys_trainer import DeepPhysTrainer
        trainer = DeepPhysTrainer(model, cfg, unified_logger, train_loader, val_loader, test_loader=test_loader,    
                                  label_fps=cfg.train.data.process.label.label_fps,
                                  total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name == "tscan":
        from trainer.tscan_trainer import TSCANTrainer
        trainer = TSCANTrainer(model, cfg, unified_logger, train_loader, val_loader, test_loader=test_loader,
                               label_fps=cfg.train.data.process.label.label_fps,
                               total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name == "RhythmFormer":
        from trainer.rhythmformer_trainer import RhythmFormerTrainer
        trainer = RhythmFormerTrainer(model, cfg, unified_logger, train_loader, val_loader, test_loader=test_loader,
                                      label_fps=cfg.train.data.process.label.label_fps,
                                      total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name == "PhysFormer":
        from trainer.physformer_trainer import PhysFormerTrainer
        trainer = PhysFormerTrainer(model, cfg, unified_logger, train_loader, val_loader, 
                                   
                                    total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name == "PhysNet":
        from trainer.physnet_trainer import PhysnetTrainer
        trainer = PhysnetTrainer(model, cfg, unified_logger, train_loader, val_loader, 
                             
                                 total_epoch=cfg.train.num_epochs)
    elif cfg.model.model_name == "EfficientPhys":
        from trainer.efficientphys_trainer import EfficientPhysTrainer
        trainer = EfficientPhysTrainer(model, cfg, unified_logger, train_loader, val_loader, 
                                 total_epoch=cfg.train.num_epochs)
    logger.info(f"Model: {cfg.model.model_name}")
    logger.info(f"Training for {cfg.train.num_epochs} epochs")
    
    # 4. Train model
    if trainer is not None: 
        trainer.fit(only_test=(cfg.mode == "test"))


if __name__ == "__main__":
    main()
    
    
    
    
