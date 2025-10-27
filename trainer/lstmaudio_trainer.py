import os
import pickle

import numpy as np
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

class LSTMTrainer:
    def __init__(self, model, 
                    cfg: Config,
                    tf_writer,
                    train_loader,
                    val_loader,
                    test_loader=None,
                    early_stopping=None,
                    total_epoch=50,
                    metric=["mae", "rmse", "mape", "pearson"],
                    evaluation_method="FFT",
                    label_fps=30,
                    print_freq=20,
                    test_output_dir = "testaudio/"):


        self.best_model_path = "best_model_audiolstm1.pth"#######

        self.test_output_dir = test_output_dir

        self.model = model.to(cfg.hardware.device)
        # self.criterion = CombinedFocalSimilarityFrequencyLoss(
        #     alpha=cfg.train.loss_weights.alpha, 
        #     gamma=cfg.train.loss_weights.gamma, 
        #     focal_weight=cfg.train.loss_weights.focal_weight,
        #     similarity_weight=cfg.train.loss_weights.similarity_weight, 
        #     frequency_weight=cfg.train.loss_weights.frequency_weight,
        #     use_bandpass=cfg.train.use_bandpass,).to(cfg.hardware.device)
        
        self.criterion = nn.MSELoss()
        
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                            self.optimizer, 
                            max_lr=cfg.train.lr, 
                            epochs=cfg.train.num_epochs, 
                            steps_per_epoch=len(train_loader)
        )

        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        self.total_epoch = total_epoch
        
        self.early_stopping = early_stopping
        
        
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
            logger.debug(f"target shape: {target.shape}")
            audio = audio.float().cuda()
            logger.debug(f"audio shape: {audio.shape}")
            # ts = ts.float().cuda().unsqueeze(-1)
            target_var = target
            
            # 4. judge whether to enable audio or video
            ...
            
            # 5. Forward pass
            output = self.model(audio)
            
            # 6. Compute loss
            loss = self.criterion(output, target_var)
            
            tf_writer.add_scalar('loss/train_loss', loss.item(), \
                epoch * len(train_loader) + i)
            # tf_writer.add_scalar('loss/train_focal_loss', focal_loss.item(), \
            #     epoch * len(train_loader) + i)
            # tf_writer.add_scalar('loss/train_cosine_loss', cosine_loss.item(), \
            #     epoch * len(train_loader) + i)
            # tf_writer.add_scalar('loss/train_frequency_loss', frequency_loss.item(), \
            #     epoch * len(train_loader) + i)
            
            losses.update(loss.item(), video.size(0))
            # focal_losses.update(focal_loss.item(), video.size(0))
            # cosine_losses.update(cosine_loss.item(), video.size(0))
            # frequency_losses.update(frequency_loss.item(), video.size(0))
            
            # 7. Backward pass
  
            self.optimizer.zero_grad()
            
            loss.backward()
            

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
                # fig = plt.figure()
                # plt.plot(output[0,...].cpu().detach().numpy(), label='output', color="b")
                # plt.plot(target[0,...].cpu().detach().numpy(), label='target', color="orange")
                # self.tf_writer.add_figure('train_output', fig, epoch * len(self.train_loader) + i)
                # self.tf_writer.add_images('train_input/0', video[:,0,...].squeeze(), epoch * len(self.train_loader) + i)
                # self.tf_writer.add_images('train_input/5', video[:,5,...].squeeze(), epoch * len(self.train_loader) + i)
                # self.tf_writer.add_images('train_input/-5', video[:,-5,...].squeeze(), epoch * len(self.train_loader) + i)
                # self.tf_writer.add_images('train_input/-1', video[:,-1,...].squeeze(), epoch * len(self.train_loader) + i)
                
                
                fig = plt.figure()
                outputs_norm = F.normalize(output, p=2, dim=1)
                targets_norm = F.normalize(target, p=2, dim=1)
                plt.plot(outputs_norm[0,...].cpu().detach().numpy(), label='output_norm', color = "b")
                plt.plot(targets_norm[0,...].cpu().detach().numpy(), label='target_norm', color = "orange")
                self.tf_writer.add_figure('train_output_norm', fig, epoch * len(self.train_loader) + i)
                
                logger.info(('Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t'
                            'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                            'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                            'Loss {loss.val:.4f} ({loss.avg:.4f})\t'.format(
                                epoch, i, len(self.train_loader), batch_time=batch_time, data_time=data_time, loss=losses,
                                lr=self.optimizer.param_groups[-1]['lr'],)))  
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
                logger.debug(f"audio shape: {audio.shape}")
                # ts = ts.float().cuda().unsqueeze(-1)
                # video = video.float().cuda()
                
                # 5. judge whether to enable audio or video
                ...
                
                # 6. Forward pass
                output = self.model(audio)

                loss = self.criterion(output, target)
                
                tf_writer.add_scalar('loss/val_loss', loss.item(), \
                    epoch * len(val_loader) + i)
                # tf_writer.add_scalar('loss/val_focal_loss', focal_loss.item(), \
                #     epoch * len(val_loader) + i)
                # tf_writer.add_scalar('loss/val_cosine_loss', cosine_loss.item(), \
                #     epoch * len(val_loader) + i)
                # tf_writer.add_scalar('loss/val_frequency_loss', frequency_loss.item(), \
                #     epoch * len(val_loader) + i)
                
                if i == 0:
                    targets = target
                    outputs = output
                else:
                    targets = torch.cat((targets, target), 0)
                    outputs = torch.cat((outputs, output), 0)
                
                
                losses.update(loss.item(), audio.size(0))
                # focal_losses.update(focal_loss.item(), audio.size(0))
                # cosine_losses.update(cosine_loss.item(), audio.size(0))
                # frequency_losses.update(frequency_loss.item(), audio.size(0))
                
                fig = plt.figure()
                plt.plot(output[0,...].cpu().detach().numpy(), label='output', color = "b")
                plt.plot(target[0,...].cpu().detach().numpy(), label='target', color = "orange")
                tf_writer.add_figure('val_output', fig, epoch * len(val_loader) + i)
                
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
                        'Loss {loss.val:.4f} ({loss.avg:.4f})\t'.format(
                            i, len(val_loader), batch_time=batch_time, loss=losses,
                                )))
        logger.info(('Testing Results: Loss {loss.avg:.5f}'
            .format(loss=losses)))
        evaluate_metrics = calculate_metrics(outputs, targets, 
                                            metrics=self.metric,
                                            evaluation_method=self.evaluation_method,
                                            tf_writer=tf_writer,
                                             fs=self.cfg.test.data.process.label.label_fps,
                                            )
        rich.print(utils.make_table(evaluate_metrics))
        tf_writer.add_scalar("valid/mae", evaluate_metrics["mae"]["value"], epoch)
        tf_writer.add_scalar("valid/rmse", evaluate_metrics["rmse"]["value"], epoch)
        tf_writer.add_scalar("valid/mape", evaluate_metrics["mape"]["value"], epoch)
        return losses.avg
    
    
    def test(self, test_loader, tf_writer, use_last=False, best_epoch_ckpt=None, save_output=False):
        logger.info("Testing")
        print(len(test_loader))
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

                


                #print(target.shape,"target.shape in test")
                target_var = target.float().cuda()

                
                audio = audio.float().cuda()
                #logger.debug(f"audio shape: {audio.shape}")
                # ts = ts.float().cuda().unsqueeze(-1)
                
                
                # 4. judge whether to enable audio or video
                ...
                
                # 5. Forward pass
                output = self.model(audio)
                target_var.squeeze(1)
                target_var.view(-1, 520)
                
                file_name = batch[-1]
                #logger.debug(f"File name: {file_name}")
                idx = file_name[0].split("_")[0]
                iidx = file_name[0].split("_")[1]
                device = file_name[0].split("_")[2].split(".")[0]
                assert idx.isdigit(), "File name does not contain index"
                idx = int(idx)

                # 检查idx是否已经存在
                if idx not in idx_set:
                    idx_list.append(idx)
                    device_list.append(device)
                    idx_set.add(idx)  # 添加到集合中以避免重复

                #logger.debug(f"Processing file idx {idx}")
                # B, T, C, H, W = input_var.shape
                # input_var = input_var.view(B * T, C, H, W)
                # target_var = target_var.view(-1, 520)
                
                # input_var = input_var[:(B*T)//self.frame_depth * self.frame_depth]
                # # target_var = target_var[:(B*T)//self.frame_depth * self.frame_depth]
                # logger.info(f"target_var: {target_var.shape}")

                # output = self.model(input_var)


                if idx not in output_dict.keys():
                    output_dict[idx] = output
                    target_dict[idx] = target_var
                else:
                    output_dict[idx] = torch.cat((output_dict[idx], output), axis=0)
                    target_dict[idx] = torch.cat((target_dict[idx], target_var), axis=0)
            
            print(idx_list,"idx_list")
            for i, idx in enumerate(idx_list):
                rich.print(f"Evaluating file idx {idx}")
                logger.info(f"output_dict[idx]: {output_dict[idx].shape}")
                logger.info(f"target_dict[idx]: {target_dict[idx].shape}")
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
                    save_name = f"{idx}_{device_list[i]}_{self.model.__class__.__name__}"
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
            best_loss = float("inf")
            for epoch in range(self.total_epoch):
                train_loss = self.train(epoch, self.train_loader, self.tf_writer)
                val_loss = self.validate(epoch, self.val_loader, self.tf_writer)

                if val_loss < best_loss:
                    best_loss = val_loss
                    torch.save(self.model.state_dict(), self.best_model_path)
                    logger.info(f"Best model saved at epoch {epoch}")

                logger.info(
                    f"Epoch {epoch} - Train Loss: {train_loss}, Val Loss: {val_loss}"
                )

            logger.info("Training finished")
        self.test(self.test_loader, self.tf_writer, use_last=False, best_epoch_ckpt=self.best_model_path, save_output=True)
    
            

