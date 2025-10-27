from helpers import utils
from helpers.model_fct import get_optimizer_cardionet, get_scheduler_cardionet
from evaluate.loss import CombinedFocalSimilarityFrequencyLoss
from evaluate.weighted_loss import weighted_loss, weighted_loss_sigmoid, weighted_loss_sigmoid_inverse, weighted_loss_sigmoid_wa
from evaluate.evaluate_metric import calculate_metrics
from configs.config import Config
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from loguru import logger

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
                    print_freq=20):
        self.model = model.to(cfg.hardware.device)
        self.criterion = CombinedFocalSimilarityFrequencyLoss(
            alpha=cfg.train.loss_weights.alpha, 
            gamma=cfg.train.loss_weights.gamma, 
            focal_weight=cfg.train.loss_weights.focal_weight,
            similarity_weight=cfg.train.loss_weights.similarity_weight, 
            frequency_weight=cfg.train.loss_weights.frequency_weight,
            use_bandpass=cfg.train.use_bandpass,).to(cfg.hardware.device)
        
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
    
    def train(self, epoch, train_loader, tf_writer):
        # 1. Define average meters
        batch_time = utils.AverageMeter()
        data_time = utils.AverageMeter()
        losses = utils.AverageMeter()
        focal_losses = utils.AverageMeter()
        cosine_losses = utils.AverageMeter()
        frequency_losses = utils.AverageMeter()
        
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
            loss, focal_loss, cosine_loss, frequency_loss = self.criterion(output, target_var)
            
            tf_writer.add_scalar('loss/train_loss', loss.item(), \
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
                })
                fig = plt.figure()
                
                plt.plot(output[0,...].cpu().detach().numpy(), label='output', color="b")
                plt.plot(target[0,...].cpu().detach().numpy() + 5, label='target', color="orange")
                self.tf_writer.add_figure('train_output', fig, epoch * len(self.train_loader) + i)
                
                self.tf_writer.add_images('train_input/0', video[:,0,...].squeeze(), epoch * len(self.train_loader) + i)
                self.tf_writer.add_images('train_input/5', video[:,5,...].squeeze(), epoch * len(self.train_loader) + i)
                self.tf_writer.add_images('train_input/-5', video[:,-5,...].squeeze(), epoch * len(self.train_loader) + i)
                self.tf_writer.add_images('train_input/-1', video[:,-1,...].squeeze(), epoch * len(self.train_loader) + i)
                
                fig = plt.figure()
                outputs_norm = F.normalize(output, p=2, dim=1)
                targets_norm = F.normalize(target, p=2, dim=1)
                plt.plot(outputs_norm[0,...].cpu().detach().numpy(), label='output_norm', color = "b")
                plt.plot(targets_norm[0,...].cpu().detach().numpy(), label='target_norm', color = "orange")
                self.tf_writer.add_figure('train_output_norm', fig, epoch * len(self.train_loader) + i)
                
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

                loss, focal_loss, cosine_loss, frequency_loss = self.criterion(output, target)
                
                tf_writer.add_scalar('loss/val_loss', loss.item(), \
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
                plt.plot(output[0,...].cpu().detach().numpy(), label='output', color = "b")
                plt.plot(target[0,...].cpu().detach().numpy() + 5, label='target', color = "orange")
                tf_writer.add_figure('val_output', fig, epoch * len(val_loader) + i)
                
                tf_writer.add_images('valid_input/0', video[:,0,...].squeeze(), epoch * len(val_loader) + i)
                tf_writer.add_images('valid_input/5', video[:,5,...].squeeze(), epoch * len(val_loader) + i)
                tf_writer.add_images('valid_input/-5', video[:,-5,...].squeeze(), epoch * len(val_loader) + i)
                tf_writer.add_images('valid_input/-1', video[:,-1,...].squeeze(), epoch * len(val_loader) + i)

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
    
    
    def fit(self):
        best_loss = float('inf')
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
            
            is_best = val_loss < best_loss
            best_loss = min(val_loss, best_loss)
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
        self.tf_writer.close()

