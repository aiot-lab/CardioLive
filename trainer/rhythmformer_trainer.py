import os
import torch
import torch.optim as optim
import random
from tqdm import tqdm
import numpy as np
from matplotlib import pyplot as plt
from loguru import logger
import time
import rich
import pickle

from helpers import utils
from evaluate.evaluate_metric import calculate_metrics
from configs.config import Config
from evaluate.loss import RhythmFormer_Loss
from baseline.RhythmFormer.evaluation.post_process import calculate_hr
from baseline.RhythmFormer.neural_methods.model.RhythmFormer import RhythmFormer


class RhythmFormerTrainer:
    def __init__(
        self,
        model,
        cfg: Config,
        tf_writer,
        train_loader,
        val_loader,
        test_loader,
        total_epoch=50,
        metric=["mae", "rmse", "mape", "pearson"],
        evaluation_method="FFT",
        label_fps=30,
        print_freq=20,
        log_freq=10,
        k_batches=5,
        test_output_dir = "test4/"
    ):  
        self.best_model_path = "best_model_rhythmformer.pth"#######
        self.k_batches = k_batches  
        self.test_output_dir = test_output_dir



        self.model = model
        self.criterion = RhythmFormer_Loss().to(cfg.hardware.device)
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=cfg.train.lr,
            epochs=total_epoch,
            steps_per_epoch=len(train_loader),
        )

        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.total_epoch = total_epoch
        self.metric = metric
        self.evaluation_method = evaluation_method
        self.label_fps = label_fps
        self.tf_writer = tf_writer
        self.print_freq = print_freq
        self.log_freq = log_freq
        self.min_valid_loss = None
        self.best_epoch = 0
        self.diff_flag = 0
        # if cfg.train.data.preprocess.label_type == "DiffNormalized":
        #     self.diff_flag = 1

        self.step_tracker = utils.GlobalStepTracker()

    def train(self, epoch, train_loader, tf_writer):
        batch_time = utils.AverageMeter()
        data_time = utils.AverageMeter()
        losses = utils.AverageMeter()
        end = time.time()
        self.model.train()

        pbar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Train / Epoch {epoch}",
        )
        for i, batch in pbar:
            data, target = batch[0].float(), batch[2].float()

            data_time.update(time.time() - end)
            target_var = target.to(self.cfg.hardware.device)
            input_var = data.to(self.cfg.hardware.device)

            N, D, C, H, W = input_var.shape  # 确保输入形状为 (N, D, C, H, W)

            self.optimizer.zero_grad()
            pred_ppg = self.model(input_var)
            pred_ppg = (
                pred_ppg - torch.mean(pred_ppg, axis=-1).view(-1, 1)
            ) / torch.std(pred_ppg, axis=-1).view(-1, 1)  # normalize




            loss = 0.0
            for ib in range(N):
                loss += self.criterion(
                    pred_ppg[ib], target_var[ib], epoch, 130, self.diff_flag
                )
            loss /= N

            tf_writer.add_scalar(
                "loss/train_loss", loss.item(), epoch * len(train_loader) + i
            )
            losses.update(loss.item(), data.size(0))
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            self.step_tracker.increment()
            batch_time.update(time.time() - end)
            end = time.time()
            pbar.set_postfix(loss=losses.avg, lr=self.optimizer.param_groups[-1]["lr"])

            if i % self.print_freq == 0:
                fig = plt.figure()
                plt.plot(
                    target_var.view(N, -1)[0].cpu().detach().numpy(),
                    label="target",
                    color="orange",
                )
                plt.plot(
                    pred_ppg.view(N, -1)[0].cpu().detach().numpy(),
                    label="output",
                    color="b",
                )
                tf_writer.add_figure("train_output", fig, epoch * len(train_loader) + i)
                logger.info(
                    (
                        "Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t"
                        "Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                        "Data {data_time.val:.3f} ({data_time.avg:.3f})\t"
                        "Loss {loss.val:.4f} ({loss.avg:.4f})\t".format(
                            epoch,
                            i,
                            len(train_loader),
                            batch_time=batch_time,
                            data_time=data_time,
                            loss=losses,
                            lr=self.optimizer.param_groups[-1]["lr"],
                        )
                    )
                )

        return losses.avg

    def validate(self, epoch, val_loader, tf_writer,save_output=False):
        batch_time = utils.AverageMeter()
        data_time = utils.AverageMeter()
        losses = utils.AverageMeter()
        end = time.time()
        self.model.eval()

        pbar = tqdm(
            enumerate(val_loader), total=len(val_loader), desc=f"Val / Epoch {epoch}"
        )
        with torch.no_grad():
            for i, batch in pbar:
                data, target = batch[0].float(), batch[2].float()
                data_time.update(time.time() - end)
                target_var = target.to(self.cfg.hardware.device)
                input_var = data.to(self.cfg.hardware.device)

                N, D, C, H, W = input_var.shape  # 确保输入形状为 (N, D, C, H, W)

                pred_ppg = self.model(input_var)
                pred_ppg = (
                    pred_ppg - torch.mean(pred_ppg, axis=-1).view(-1, 1)
                ) / torch.std(pred_ppg, axis=-1).view(-1, 1)  # normalize

                if i == 0:
                    targets = target_var.view(N, -1)
                    outputs = pred_ppg.view(N, -1)
                else:
                    targets = torch.cat((targets, target_var.view(N, -1)), 0)
                    outputs = torch.cat((outputs, pred_ppg.view(N, -1)), 0)

                loss = 0.0
                for ib in range(N):
                    loss += self.criterion(
                        pred_ppg[ib],
                        target_var[ib],
                        epoch,
                        130,
                        self.diff_flag,
                    )
                loss /= N

                tf_writer.add_scalar(
                    "loss/val_loss", loss.item(), epoch * len(val_loader) + i
                )
                losses.update(loss.item(), data.size(0))
                batch_time.update(time.time() - end)
                end = time.time()
                pbar.set_postfix(loss=losses.avg)

                fig = plt.figure()
                plt.plot(
                    target_var.view(N, -1)[0].cpu().detach().numpy(),
                    label="target",
                    color="orange",
                )
                plt.plot(
                    pred_ppg.view(N, -1)[0].cpu().detach().numpy(),
                    label="output",
                    color="b",
                )
                tf_writer.add_figure("val_output", fig, epoch * len(val_loader) + i)
                
                # if save_output and i < self.k_batches:
                #     # Save output
                #     data_dict = {
                #         "condition": "default",
                #         "gt": target_var.view(N, -1)[0].cpu().detach().numpy().tolist(),
                #         "preds": [
                #             {
                #                 "name": "rhythmformer",
                #                 "value": pred_ppg.view(N, -1)[0].cpu().detach().numpy().tolist()
                #             }
                #         ],
                #         "fs": "30"
                #     }
                #     npy_dir = "plot/rhythmformer/vah_nofilter"
                #     npy_filename = os.path.join(npy_dir, f"val_output_batch_{i}.npy")
                #     os.makedirs(npy_dir, exist_ok=True)
                #     np.save(npy_filename, data_dict)

                if i % self.print_freq == 0:
                    logger.info(
                        (
                            "Test: [{0}/{1}]\t"
                            "Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                            "Loss {loss.val:.4f} ({loss.avg:.4f})\t".format(
                                i,
                                len(val_loader),
                                batch_time=batch_time,
                                loss=losses,
                            )
                        )
                    )
        print("outputs shape: ", outputs.shape)
        evaluate_metrics = calculate_metrics(
            outputs,
            targets,
            metrics=self.metric,
            evaluation_method=self.evaluation_method,
            tf_writer=tf_writer,
            fs=self.cfg.test.data.process.label.label_fps, # !!!!!!!!!!!!!!!!
        )
        rich.print(utils.make_table(evaluate_metrics))
        tf_writer.add_scalar("valid/mae", evaluate_metrics["mae"]["value"], epoch)
        tf_writer.add_scalar("valid/rmse", evaluate_metrics["rmse"]["value"], epoch)
        tf_writer.add_scalar("valid/mape", evaluate_metrics["mape"]["value"], epoch)
        return losses.avg







    def test(self, test_loader, tf_writer, use_last=False, best_epoch_ckpt=None, save_output=False):
        logger.info("Testing")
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
                data, target = batch[0].float(), batch[2].float()
                target_var = target.to(self.cfg.hardware.device)
                input_var = data.to(self.cfg.hardware.device)

                file_name = batch[-1]
                logger.debug(f"File name: {file_name}")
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



                logger.debug(f"Processing file idx {idx}")
                
                
                target_var = target_var.view(-1, 520)
                N, D, C, H, W = input_var.shape  # 确保输入形状为 (N, D, C, H, W)

                pred_ppg = self.model(input_var)
                pred_ppg = (
                    pred_ppg - torch.mean(pred_ppg, axis=-1).view(-1, 1)
                ) / torch.std(pred_ppg, axis=-1).view(-1, 1)  # normalize
                
                if idx not in output_dict.keys():
                    output_dict[idx] = pred_ppg
                    target_dict[idx] = target_var
                else:
                    output_dict[idx] = torch.cat((output_dict[idx], pred_ppg), axis=0)
                    target_dict[idx] = torch.cat((target_dict[idx], target_var), axis=0)
            
            print(idx_list,"idx_list")
            for i, idx in enumerate(idx_list):
                rich.print(f"Evaluating file idx {idx}")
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
                

                # if i == 0:
                #     targets = target_var.view(N, -1)
                #     outputs = pred_ppg.view(N, -1)
                # else:
                #     targets = torch.cat((targets, target_var.view(N, -1)), 0)
                #     outputs = torch.cat((outputs, pred_ppg.view(N, -1)), 0)

        

                # fig = plt.figure()
                # plt.plot(
                #     target_var.view(N, -1)[0].cpu().detach().numpy(),
                #     label="target",
                #     color="orange",
                # )
                # plt.plot(
                #     pred_ppg.view(N, -1)[0].cpu().detach().numpy(),
                #     label="output",
                #     color="b",
                # )
                # tf_writer.add_figure("val_output", fig, epoch * len(val_loader) + i)
                
                # if save_output and i < self.k_batches:
                #     # Save output
                #     data_dict = {
                #         "condition": "default",
                #         "gt": target_var.view(N, -1)[0].cpu().detach().numpy().tolist(),
                #         "preds": [
                #             {
                #                 "name": "rhythmformer",
                #                 "value": pred_ppg.view(N, -1)[0].cpu().detach().numpy().tolist()
                #             }
                #         ],
                #         "fs": "30"
                #     }
                #     npy_dir = "plot/rhythmformer/vah_nofilter"
                #     npy_filename = os.path.join(npy_dir, f"val_output_batch_{i}.npy")
                #     os.makedirs(npy_dir, exist_ok=True)
                #     np.save(npy_filename, data_dict)

                # if i % self.print_freq == 0:
                #     logger.info(
                #         (
                #             "Test: [{0}/{1}]\t"
                #             "Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                #             "Loss {loss.val:.4f} ({loss.avg:.4f})\t".format(
                #                 i,
                #                 len(val_loader),
                #                 batch_time=batch_time,
                #                 loss=losses,
                #             )
                #         )
                #     )
        # print("outputs shape: ", outputs.shape)
        # evaluate_metrics = calculate_metrics(
        #     outputs,
        #     targets,
        #     metrics=self.metric,
        #     evaluation_method=self.evaluation_method,
        #     tf_writer=tf_writer,
        # )
        # rich.print(utils.make_table(evaluate_metrics))
        # tf_writer.add_scalar("valid/mae", evaluate_metrics["mae"]["value"], epoch)
        # tf_writer.add_scalar("valid/rmse", evaluate_metrics["rmse"]["value"], epoch)
        # tf_writer.add_scalar("valid/mape", evaluate_metrics["mape"]["value"], epoch)



    # def test(self, data_loader):
    #     if data_loader["test"] is None:
    #         raise ValueError("No data for test")

    #     print("")
    #     print("===Testing===")
    #     if self.cfg.toolbox_mode == "only_test":
    #         if not os.path.exists(self.cfg.inference.model_path):
    #             raise ValueError(
    #                 "Inference model path error! Please check INFERENCE.MODEL_PATH in your yaml."
    #             )
    #         self.model.load_state_dict(torch.load(self.cfg.inference.model_path))
    #         print("Testing uses pretrained model!")
    #     else:
    #         if self.cfg.test.use_last_epoch:
    #             last_epoch_model_path = os.path.join(
    #                 self.cfg.model.model_dir,
    #                 self.cfg.train.model_file_name
    #                 + "_Epoch"
    #                 + str(self.total_epoch - 1)
    #                 + ".pth",
    #             )
    #             print("Testing uses last epoch as non-pretrained model!")
    #             print(last_epoch_model_path)
    #             self.model.load_state_dict(torch.load(last_epoch_model_path))
    #         else:
    #             best_model_path = os.path.join(
    #                 self.cfg.model.model_dir,
    #                 self.cfg.train.model_file_name
    #                 + "_Epoch"
    #                 + str(self.best_epoch)
    #                 + ".pth",
    #             )
    #             print(
    #                 "Testing uses best epoch selected using model selection as non-pretrained model!"
    #             )
    #             print(best_model_path)
    #             self.model.load_state_dict(torch.load(best_model_path))

    #     self.model = self.model.to(self.cfg.hardware.device)
    #     self.model.eval()
    #     with torch.no_grad():
    #         predictions = dict()
    #         labels = dict()
    #         for _, test_batch in enumerate(data_loader["test"]):
    #             batch_size = test_batch[0].shape[0]
    #             chunk_len = self.cfg.train.data.preprocess.chunk_length
    #             data_test, labels_test = (
    #                 test_batch[0].to(self.cfg.hardware.device),
    #                 test_batch[1].to(self.cfg.hardware.device),
    #             )
    #             pred_ppg_test = self.model(data_test)
    #             pred_ppg_test = (
    #                 pred_ppg_test - torch.mean(pred_ppg_test, axis=-1).view(-1, 1)
    #             ) / torch.std(pred_ppg_test, axis=-1).view(-1, 1)  # normalize
    #             labels_test = labels_test.view(-1, 1)
    #             pred_ppg_test = pred_ppg_test.view(-1, 1)
    #             for ib in range(batch_size):
    #                 subj_index = test_batch[2][ib]
    #                 sort_index = int(test_batch[3][ib])
    #                 if subj_index not in predictions.keys():
    #                     predictions[subj_index] = dict()
    #                     labels[subj_index] = dict()
    #                 predictions[subj_index][sort_index] = pred_ppg_test[
    #                     ib * chunk_len : (ib + 1) * chunk_len
    #                 ]
    #                 labels[subj_index][sort_index] = labels_test[
    #                     ib * chunk_len : (ib + 1) * chunk_len
    #                 ]
    #         print(" ")
    #         calculate_metrics(predictions, labels, self.cfg)
    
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



    def save_model(self, epoch):
        if not os.path.exists(self.cfg.model.model_dir):
            os.makedirs(self.cfg.model.model_dir)
        model_path = os.path.join(
            self.cfg.model.model_dir,
            self.cfg.train.model_file_name + "_Epoch" + str(epoch) + ".pth",
        )
        torch.save(self.model.state_dict(), model_path)
        print("Saved Model Path: ", model_path)

    def data_augmentation(self, data, labels):
        N, D, C, H, W = data.shape
        data_aug = np.zeros((N, D, C, H, W))
        labels_aug = np.zeros((N, D))
        for idx in range(N):
            gt_hr_fft, _ = calculate_hr(
                labels[idx],
                labels[idx],
                diff_flag=self.diff_flag,
                fs=self.cfg.valid.data.fs,
            )
            rand1 = random.random()
            rand2 = random.random()
            rand3 = random.randint(0, D // 2 - 1)
            if rand1 < 0.5:
                if gt_hr_fft > 90:
                    for tt in range(rand3, rand3 + D):
                        if tt % 2 == 0:
                            data_aug[idx, tt - rand3, :, :, :] = data[
                                idx, tt // 2, :, :, :
                            ]
                            labels_aug[idx, tt - rand3] = labels[idx, tt // 2]
                        else:
                            data_aug[idx, tt - rand3, :, :, :] = (
                                data[idx, tt // 2, :, :, :] / 2
                                + data[idx, tt // 2 + 1, :, :, :] / 2
                            )
                            labels_aug[idx, tt - rand3] = (
                                labels[idx, tt // 2] / 2 + labels[idx, tt // 2 + 1] / 2
                            )
                elif gt_hr_fft < 75:
                    for tt in range(D):
                        if tt < D / 2:
                            data_aug[idx, tt, :, :, :] = data[idx, tt * 2, :, :, :]
                            labels_aug[idx, tt] = labels[idx, tt * 2]
                        else:
                            data_aug[idx, tt, :, :, :] = data_aug[
                                idx, tt - D // 2, :, :, :
                            ]
                            labels_aug[idx, tt] = labels_aug[idx, tt - D // 2]
                else:
                    data_aug[idx] = data[idx]
                    labels_aug[idx] = labels[idx]
            else:
                data_aug[idx] = data[idx]
                labels_aug[idx] = labels[idx]
        data_aug = torch.tensor(data_aug).float()
        labels_aug = torch.tensor(labels_aug).float()
        if rand2 < 0.5:
            data_aug = torch.flip(data_aug, dims=[4])
        data = data_aug
        labels = labels_aug
        return data, labels
