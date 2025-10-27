from helpers import utils
from helpers.model_fct import get_optimizer_cardionet, get_scheduler_cardionet
from evaluate.loss import CombinedRPeakFocalSimilarityFrequencyLoss
from evaluate.weighted_loss import weighted_loss, weighted_loss_sigmoid, weighted_loss_sigmoid_inverse, weighted_loss_sigmoid_wa
from evaluate.evaluate_metric import calculate_metrics
from configs.config import Config
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from loguru import logger
import os
import pickle
import numpy as np
import torch.nn.functional as F

import time
import rich
from tqdm import tqdm

class CardioNetTrainer:
    def __init__(self, model, 
                    cfg: Config,
                    tf_writer,
                    train_loader,
                    val_loader,
                    enable_audio=False,
                    enable_video=True,
                    use_sep_optim=False,
                    test_loader=None,
                    early_stopping=None,
                    total_epoch=50,
                    epoch_thres=20,
                    freeze_audio=False,
                    metric=["mae", "rmse", "mape", "pearson"],
                    evaluation_method="FFT",
                    label_fps=30,
                    print_freq=20,
                    use_last=False,
                    test_output_dir = "test1/"):
        self.model = model.to(cfg.hardware.device)
        self.criterion = CombinedRPeakFocalSimilarityFrequencyLoss(
            alpha=cfg.train.loss_weights.alpha, 
            gamma=cfg.train.loss_weights.gamma, 
            focal_weight=cfg.train.loss_weights.focal_weight,
            similarity_weight=cfg.train.loss_weights.similarity_weight, 
            frequency_weight=cfg.train.loss_weights.frequency_weight,
            peak_loss_weight=cfg.train.loss_weights.peak_loss_weight,
            fs=cfg.train.data.process.label.label_fps,
        ).to(cfg.hardware.device)
        
        self.optimizer, self.audio_optimizer, self.video_optimizer, self.fusion_optimizer = \
            get_optimizer_cardionet(cfg, model, use_sep_optim)
        self.scheduler, self.audio_scheduler, self.video_scheduler, self.fusion_scheduler = \
            get_scheduler_cardionet(cfg, 
                                    self.optimizer, 
                                    len(train_loader), 
                                    use_sep_optim, 
                                    self.audio_optimizer, 
                                    self.video_optimizer, 
                                    self.fusion_optimizer)

        self.cfg = cfg
        self.use_sep_optim = use_sep_optim
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        self.total_epoch = total_epoch
        
        self.early_stopping = early_stopping
        
        self.enable_audio = enable_audio
        self.enable_video = enable_video
        
        self.metric = metric
        self.evaluation_method = evaluation_method
        self.label_fps = label_fps
        
        self.tf_writer = tf_writer
        self.print_freq = print_freq
        
        self.use_last = use_last
        
        if cfg.mode == "test":
            if cfg.test.ckpt_path is not None and os.path.exists(cfg.test.ckpt_path):
                self.best_model_path = cfg.test.ckpt_path
                self.use_last = False
            else:
                self.best_model_path = None
                self.use_last = True
        self.test_output_dir = test_output_dir
    
    def train(self, epoch, train_loader, tf_writer):
        # 1. Define average meters
        batch_time = utils.AverageMeter()
        data_time = utils.AverageMeter()
        losses = utils.AverageMeter()
        focal_losses = utils.AverageMeter()
        cosine_losses = utils.AverageMeter()
        frequency_losses = utils.AverageMeter()
        r_peak_losses = utils.AverageMeter()
        
        end = time.time()
        
        self.model = self.model.to(self.cfg.hardware.device)
        
        # 2. Set model to train mode
        self.model.train()
        
        pbar = tqdm(enumerate(train_loader), 
                    total=len(train_loader), 
                    desc=f"Train / Epoch {epoch}")
        
        for i, batch in pbar:
            # 3. Load data in device
            video, audio, target, ts = batch[0], batch[1], batch[2], batch[3]
            data_time.update(time.time() - end)
            
            target = target.float().cuda()
            target = target.squeeze()
            video = video.float().cuda()
            audio = audio.float().cuda()
            ts = ts.float().cuda().unsqueeze(-1)
            target_var = target
            
            # 4. judge whether to enable audio or video
            ...
            
            # 5. Forward pass
            output = self.model(video, audio, ts, 
                                enable_audio=self.enable_audio, 
                                enable_video=self.enable_video)
            
            # 6. Compute loss
            loss, r_peak_loss, focal_loss, cosine_loss, frequency_loss = self.criterion(output, target_var)
            
            tf_writer.add_scalar('loss/train_loss', loss.item(), \
                epoch * len(train_loader) + i)
            tf_writer.add_scalar('loss/train_r_peak_loss', r_peak_loss.item(), \
                epoch * len(train_loader) + i)
            tf_writer.add_scalar('loss/train_focal_loss', focal_loss.item(), \
                epoch * len(train_loader) + i)
            tf_writer.add_scalar('loss/train_cosine_loss', cosine_loss.item(), \
                epoch * len(train_loader) + i)
            tf_writer.add_scalar('loss/train_frequency_loss', frequency_loss.item(), \
                epoch * len(train_loader) + i)
            
            losses.update(loss.item(), video.size(0))
            focal_losses.update(focal_loss.item(), video.size(0))
            cosine_losses.update(cosine_loss.item(), video.size(0))
            frequency_losses.update(frequency_loss.item(), video.size(0))
            r_peak_losses.update(r_peak_loss.item(), video.size(0))
            
            # 7. Backward pass
            if self.use_sep_optim:
                if self.audio_optimizer is not None:
                    self.audio_optimizer.zero_grad()
                self.video_optimizer.zero_grad()
                self.fusion_optimizer.zero_grad()
            else:
                self.optimizer.zero_grad()
            
            loss.backward()
            
            if self.use_sep_optim:
                if self.audio_optimizer is not None:
                    self.audio_optimizer.step()
                self.video_optimizer.step()
                self.fusion_optimizer.step()
                
                if self.audio_scheduler is not None:
                    self.audio_scheduler.step()
                self.video_scheduler.step()
                self.fusion_scheduler.step()
            else:
                self.optimizer.step()
                self.scheduler.step()
            
            # 8. Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            
            # 9. Log info
            if i % self.print_freq == 0:
                pbar.set_postfix({
                    'Loss': losses.avg,
                    'Focal Loss': focal_losses.avg,
                    'Cosine Loss': cosine_losses.avg,
                    'Frequency Loss': frequency_losses.avg,
                    'R Peak Loss': r_peak_losses.avg,
                })
                fig = plt.figure()
                
                plt.plot(output[0,...].cpu().detach().numpy(), label='output')
                plt.plot(target[0,...].cpu().detach().numpy() + 5, label='target')
                plt.legend()
                self.tf_writer.add_figure('train_output', fig, epoch * len(self.train_loader) + i)
                
                # self.tf_writer.add_images('train_input/0', video[:,0,...].squeeze(), epoch * len(self.train_loader) + i)
                # self.tf_writer.add_images('train_input/5', video[:,5,...].squeeze(), epoch * len(self.train_loader) + i)
                # self.tf_writer.add_images('train_input/-5', video[:,-5,...].squeeze(), epoch * len(self.train_loader) + i)
                # self.tf_writer.add_images('train_input/-1', video[:,-1,...].squeeze(), epoch * len(self.train_loader) + i)
                
                fig = plt.figure()
                plt.plot(output[0,...].cpu().detach().numpy(), label='output')
                self.tf_writer.add_figure('train_output_single', fig, epoch * len(self.train_loader) + i)
                
                
                # fig = plt.figure()
                # outputs_norm = F.normalize(output, p=2, dim=1)
                # targets_norm = F.normalize(target, p=2, dim=1)
                # plt.plot(outputs_norm[0,...].cpu().detach().numpy(), label='output_norm', color = "b")
                # plt.plot(targets_norm[0,...].cpu().detach().numpy(), label='target_norm', color = "orange")
                # self.tf_writer.add_figure('train_output_norm', fig, epoch * len(self.train_loader) + i)
                
                logger.info(('Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t'
                            'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                            'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                            'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                            'Focal Loss {focal_loss.val:.4f} ({focal_loss.avg:.4f})\t'
                            'Cosine Loss {cosine_loss.val:.4f} ({cosine_loss.avg:.4f})\t'
                            'Frequency Loss {frequency_loss.val:.4f} ({frequency_loss.avg:.4f})\t'.format(
                                epoch, i, len(self.train_loader), batch_time=batch_time, data_time=data_time, loss=losses,
                                lr=self.optimizer.param_groups[-1]['lr'],
                                focal_loss=focal_losses,
                                frequency_loss=frequency_losses,
                                cosine_loss=cosine_losses)))  
        return losses.avg    
    
    def validate(self, epoch, val_loader, tf_writer):
        # 1. Define average meters
        batch_time = utils.AverageMeter()
        losses = utils.AverageMeter()
        focal_losses = utils.AverageMeter()
        cosine_losses = utils.AverageMeter()
        frequency_losses = utils.AverageMeter()
        r_peak_losses = utils.AverageMeter()
        end = time.time()
        
        # 2. Set model to evaluation mode
        self.model.eval()
        
        # 3. Disable gradient computation
        with torch.no_grad():
            for i, batch in tqdm(enumerate(self.val_loader), total=len(self.val_loader), desc=f"Valid / Epoch {epoch}"):
                # 4. Load data in device
                video, audio, target, ts = batch[0], batch[1], batch[2], batch[3]
                target = target.float().cuda()
                target = target.squeeze()
                audio = audio.float().cuda()
                ts = ts.float().cuda().unsqueeze(-1)
                video = video.float().cuda()
                
                # 5. judge whether to enable audio or video
                ...
                
                # 6. Forward pass
                output = self.model(video, audio, ts, enable_audio=self.enable_audio, enable_video=self.enable_video)

                loss, r_peak_loss, focal_loss, cosine_loss, frequency_loss = self.criterion(output, target)
                
                tf_writer.add_scalar('loss/val_loss', loss.item(), \
                    epoch * len(val_loader) + i)
                tf_writer.add_scalar('loss/val_r_peak_loss', r_peak_loss.item(), \
                    epoch * len(val_loader) + i)
                tf_writer.add_scalar('loss/val_focal_loss', focal_loss.item(), \
                    epoch * len(val_loader) + i)
                tf_writer.add_scalar('loss/val_cosine_loss', cosine_loss.item(), \
                    epoch * len(val_loader) + i)
                tf_writer.add_scalar('loss/val_frequency_loss', frequency_loss.item(), \
                    epoch * len(val_loader) + i)
                
                if i == 0:
                    targets = target
                    outputs = output
                else:
                    targets = torch.cat((targets, target), 0)
                    outputs = torch.cat((outputs, output), 0)
                
                
                losses.update(loss.item(), video.size(0))
                focal_losses.update(focal_loss.item(), video.size(0))
                cosine_losses.update(cosine_loss.item(), video.size(0))
                frequency_losses.update(frequency_loss.item(), video.size(0))
                
                fig = plt.figure()
                plt.plot(output[0,...].cpu().detach().numpy(), label='output')
                plt.plot(target[0,...].cpu().detach().numpy() + 5, label='target')
                tf_writer.add_figure('val_output', fig, epoch * len(val_loader) + i)
                
                fig = plt.figure()
                plt.plot(output[0,...].cpu().detach().numpy(), label='output')
                tf_writer.add_figure('val_output_single', fig, epoch * len(val_loader) + i)
                
                # tf_writer.add_images('valid_input/0', video[:,0,...].squeeze(), epoch * len(val_loader) + i)
                # tf_writer.add_images('valid_input/5', video[:,5,...].squeeze(), epoch * len(val_loader) + i)
                # tf_writer.add_images('valid_input/-5', video[:,-5,...].squeeze(), epoch * len(val_loader) + i)
                # tf_writer.add_images('valid_input/-1', video[:,-1,...].squeeze(), epoch * len(val_loader) + i)

                batch_time.update(time.time() - end)
                end = time.time()

                if i % self.print_freq == 0:
                    logger.info(
                        ('Test: [{0}/{1}]\t'
                        'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                        'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                        'Focal Loss {focal_loss.val:.4f} ({focal_loss.avg:.4f})\t'
                            'Cosine Loss {cosine_loss.val:.4f} ({cosine_loss.avg:.4f})\t'
                            'Frequency Loss {frequency_loss.val:.4f} ({frequency_loss.avg:.4f})\t'.format(
                            i, len(val_loader), batch_time=batch_time, loss=losses,
                                focal_loss=focal_losses,
                                frequency_loss=frequency_losses,
                                cosine_loss=cosine_losses)))
        logger.info(('Testing Results: Loss {loss.avg:.5f}'
            .format(loss=losses)))
        evaluate_metrics = calculate_metrics(outputs, targets, 
                                            metrics=self.metric,
                                            evaluation_method=self.evaluation_method,
                                            tf_writer=tf_writer,
                                            fs=self.label_fps,
                                            )
        rich.print(utils.make_table(evaluate_metrics))
        tf_writer.add_scalar("valid/mae", evaluate_metrics["mae"]["value"], epoch)
        tf_writer.add_scalar("valid/rmse", evaluate_metrics["rmse"]["value"], epoch)
        tf_writer.add_scalar("valid/mape", evaluate_metrics["mape"]["value"], epoch)
        return losses.avg

    def test(self, test_loader, tf_writer, use_last=False, best_epoch_ckpt=None, save_output=False):
        logger.info("Testing")
        if self.test_loader is None:
            return
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), desc=f"Test1")
        self.model.eval()
        if not use_last and best_epoch_ckpt is not None:
            assert os.path.exists(best_epoch_ckpt), "Best epoch model path does not exist"
            self.model.load_state_dict(torch.load(best_epoch_ckpt))
            logger.info(f"Best epoch model loaded from {best_epoch_ckpt}")
        
        output_dict = {}
        target_dict = {}
        idx_list = []
        device_list = []
            
        idx_set = set()  # 使用集合来存储唯一的idx

        with torch.no_grad():
            for i, batch in pbar:
                video, audio, target, ts = batch[0], batch[1], batch[2], batch[3]
                target = target.float().cuda()
                target = target.squeeze().unsqueeze(0) # batch size = 1
                audio = audio.float().cuda()
                ts = ts.float().cuda().unsqueeze(-1)
                video = video.float().cuda()
                
                print(f"Video shape: {video.shape}, Audio shape: {audio.shape}, Target shape: {target.shape}")

                file_name = batch[-1]
                logger.debug(f"File name: {file_name}")
                idx = file_name[0].split("_")[0]
                iidx = file_name[0].split("_")[1]
                device = file_name[0].split("_")[2].split(".")[0]
                # assert abs(int(idx)).isdigit(), "File name does not contain index"
                idx = int(idx)

                # 检查idx是否已经存在
                if idx not in idx_set:
                    idx_list.append(idx)
                    device_list.append(device)
                    idx_set.add(idx)  # 添加到集合中以避免重复

                logger.debug(f"Processing file idx {idx}")
                
                output = self.model(video, audio, ts, enable_audio=self.enable_audio, enable_video=self.enable_video)
                
                if idx not in output_dict.keys():
                    output_dict[idx] = output
                    target_dict[idx] = target
                else:
                    output_dict[idx] = torch.cat((output_dict[idx], output), axis=0)
                    target_dict[idx] = torch.cat((target_dict[idx], target), axis=0)
            
            for i, idx in enumerate(output_dict.keys()):
                rich.print(f"Evaluating file {idx}")
                evaluate_metrics = calculate_metrics(
                    output_dict[idx],
                    target_dict[idx],
                    metrics=self.metric,
                    evaluation_method=self.evaluation_method,
                    tf_writer=None,
                    fs=self.cfg.test.data.process.label.label_fps, # !!!!!!!!!!!!!!!!
    
                )
                
                rich.print(utils.make_table(evaluate_metrics))
                
                if save_output:
                    save_name = f"{idx}_{device_list[i]}_{self.model.__class__.__name__}_{self.cfg.exp_name}" \
                        if self.cfg.exp_name is not None \
                            else f"{idx}_{device_list[i]}_{self.model.__class__.__name__}"
                    self.save_test_result(save_root=self.test_output_dir,
                                          save_identifier=save_name,
                                          output_np=output_dict[idx],
                                          target_np=target_dict[idx],
                                          evaluation_metrics=evaluate_metrics)
    
    def save_test_result(self, save_root, save_identifier, output_np, target_np, evaluation_metrics):
        save_dir = os.path.join(save_root, save_identifier)
        os.makedirs(save_dir, exist_ok=True)

        # Move tensors to CPU and convert to NumPy arrays if necessary
        if isinstance(output_np, torch.Tensor):
            output_np = output_np.cpu().numpy()
        if isinstance(target_np, torch.Tensor):
            target_np = target_np.cpu().numpy()
        
        np.save(os.path.join(save_dir, "output.npy"), output_np)
        np.save(os.path.join(save_dir, "target.npy"), target_np)

        with open(os.path.join(save_dir, "metrics.pickle"), "wb") as f:  # Use "wb" for binary mode
            pickle.dump(evaluation_metrics, f)
        
        logger.info(f"Test result saved to {save_dir}")
    
    
        
    def fit(self, only_test=False):
        if not only_test:
            best_loss = float('inf')
            best_model_root = self.cfg.exp_folder
            for epoch in range(self.total_epoch):
                logger.info(f"Epoch {epoch}/{self.total_epoch}")
                train_loss = self.train(epoch, self.train_loader, self.tf_writer)
                val_loss = self.validate(epoch, self.val_loader, self.tf_writer)
                self.tf_writer.add_scalar("train/loss", train_loss, epoch)
                self.tf_writer.add_scalar("valid/loss", val_loss, epoch)
    
                    
                self.early_stopping(val_loss)
                if self.early_stopping.early_stop:
                    logger.info("Early stopping, the loss has not improved in the last 10 epochs.")
                    break
                
            
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_model_name = f"best_{self.model.__class__.__name__}_{self.cfg.train.data.data_name}_{epoch}_{best_loss}.pth"
                    self.best_model_path = os.path.join(best_model_root, best_model_name)
                    torch.save(self.model.state_dict(), self.best_model_path)
                    logger.info(f"Best model saved at epoch {epoch}")
                self.tf_writer.add_scalar('acc/test_top1_loss', best_loss, epoch)

                logger.info(("Best loss@1: '{}'".format(best_loss)))
                self.tf_writer.flush()
                    # save_epoch = epoch + 1
                # best_file_p = utils.save_checkpoint(
                #     exp_dir=exp_folder,
                #     state={
                #         'epoch': epoch + 1,
                #         'state_dict': model.state_dict(),
                #         'optimizer': optimizer.state_dict(),
                #         'scheduler': scheduler.state_dict(),
                #         'best_loss': best_loss,
                #     }, 
                #     epoch=save_epoch, 
                #     is_best=is_best)
            logger.info(f"Training finished at epoch {epoch}")
            
        self.test(self.test_loader, self.tf_writer, use_last=self.use_last, best_epoch_ckpt=self.best_model_path, save_output=True)
        self.tf_writer.close()
        
        

