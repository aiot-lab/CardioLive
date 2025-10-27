from tqdm import tqdm
import torch
import numpy as np
import scipy
from scipy.sparse import spdiags
from scipy.signal import butter, sosfiltfilt, savgol_filter
from neurokit2 import ecg_process, ppg_process, ecg_analyze, ppg_analyze
from loguru import logger
from tensorboardX import SummaryWriter
from matplotlib import pyplot as plt

def _detrend(input_signal, lambda_value):
    """Detrend PPG signal."""
    signal_length = input_signal.shape[0]
    # observation matrix
    H = np.identity(signal_length)
    ones = np.ones(signal_length)
    minus_twos = -2 * np.ones(signal_length)
    diags_data = np.array([ones, minus_twos, ones])
    diags_index = np.array([0, 1, 2])
    D = spdiags(diags_data, diags_index,
                (signal_length - 2), signal_length).toarray()
    detrended_signal = np.dot(
        (H - np.linalg.inv(H + (lambda_value ** 2) * np.dot(D.T, D))), input_signal)
    return detrended_signal

def _next_power_of_2(x):
    """Calculate the nearest power of 2."""
    return 1 if x == 0 else 2 ** (x - 1).bit_length()

def mag2db(mag):
    """Convert magnitude to db."""
    return 20. * np.log10(mag)


def _calculate_fft_hr(hr_signal, fs=30, low_pass=1, high_pass=2.5):
    """Calculate heart rate based on PPG using Fast Fourier transform (FFT)."""
    hr_signal = np.expand_dims(hr_signal, 0)
    N = _next_power_of_2(hr_signal.shape[1])
    f_hr, pxx_hr = scipy.signal.periodogram(hr_signal, fs=fs, nfft=N, detrend=False)
    fmask_hr = np.argwhere((f_hr >= low_pass) & (f_hr <= high_pass))
    mask_hr = np.take(f_hr, fmask_hr)
    mask_pxx = np.take(pxx_hr, fmask_hr)
    fft_hr = np.take(mask_hr, np.argmax(mask_pxx, 0))[0] * 60
    return fft_hr

def _calculate_nk_hr(hr_signal, fs=30, label_type="ppg"):
    if label_type == "ppg":
        ppg_signals, info = ppg_process(hr_signal, sampling_rate=fs)
        hr = ppg_signals["PPG_Rate"].mean()
    elif label_type == "ecg":
        ecg_signals, info = ecg_process(hr_signal, sampling_rate=fs)
        hr = ecg_signals["ECG_Rate"].mean()
    return hr


def _calculate_SNR(pred_ppg_signal, hr_label, fs=30, low_pass=0.75, high_pass=2.5):
    """Calculate SNR as the ratio of the area under the curve of the frequency spectrum around the first and second harmonics 
        of the ground truth HR frequency to the area under the curve of the remainder of the frequency spectrum, from 0.75 Hz
        to 2.5 Hz. 

        Args:
            pred_ppg_signal(np.array): predicted PPG signal 
            label_ppg_signal(np.array): ground truth, label PPG signal
            fs(int or float): sampling rate of the video
        Returns:
            SNR(float): Signal-to-Noise Ratio
    """
    # Get the first and second harmonics of the ground truth HR in Hz
    # logger.debug(f"HR Label: {hr_label}")
    first_harmonic_freq = hr_label / 60
    second_harmonic_freq = 2 * first_harmonic_freq
    deviation = 6 / 60  # 6 beats/min converted to Hz (1 Hz = 60 beats/min)

    # Calculate FFT
    pred_ppg_signal = np.expand_dims(pred_ppg_signal, 0)
    N = _next_power_of_2(pred_ppg_signal.shape[1])
    f_ppg, pxx_ppg = scipy.signal.periodogram(pred_ppg_signal, fs=fs, nfft=N, detrend=False)
    # logger.debug(f"Frequency: {f_ppg.shape}, Periodogram: {pxx_ppg.shape}")

    # Calculate the indices corresponding to the frequency ranges
    cdt_1 = (f_ppg >= (first_harmonic_freq - deviation)) 
    cdt_2 = (f_ppg <= (first_harmonic_freq + deviation))
    # logger.debug(f"Condition 1: {cdt_1.shape}, Condition 2: {cdt_2.shape}")
    idx_harmonic1 = np.argwhere((f_ppg >= (first_harmonic_freq - deviation)) & (f_ppg <= (first_harmonic_freq + deviation)))
    idx_harmonic2 = np.argwhere((f_ppg >= (second_harmonic_freq - deviation)) & (f_ppg <= (second_harmonic_freq + deviation)))
    idx_remainder = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass) \
     & ~((f_ppg >= (first_harmonic_freq - deviation)) & (f_ppg <= (first_harmonic_freq + deviation))) \
     & ~((f_ppg >= (second_harmonic_freq - deviation)) & (f_ppg <= (second_harmonic_freq + deviation))))

    # Select the corresponding values from the periodogram
    pxx_ppg = np.squeeze(pxx_ppg)
    pxx_harmonic1 = pxx_ppg[idx_harmonic1]
    pxx_harmonic2 = pxx_ppg[idx_harmonic2]
    pxx_remainder = pxx_ppg[idx_remainder]

    # Calculate the signal power
    signal_power_hm1 = np.sum(pxx_harmonic1)
    signal_power_hm2 = np.sum(pxx_harmonic2)
    signal_power_rem = np.sum(pxx_remainder)

    # Calculate the SNR as the ratio of the areas
    if not signal_power_rem == 0: # catches divide by 0 runtime warning 
        SNR = mag2db((signal_power_hm1 + signal_power_hm2) / signal_power_rem)
    else:
        SNR = 0
    return SNR

def calculate_metrics(predictions, labels,
                      metrics = ['mae', 'rmse', 'mape', 'pearson', 'snr'],
                      label_process = "diff_norm",
                      use_bandpass = True,
                      evaluation_method = "FFT",
                      tf_writer: SummaryWriter = None,
                      label_type = "ppg",
                      use_hampel = True,
                      fs=30,):
    """calculate_metrics

    Calculate evaluation metrics for the predicted values.

    Args:
        predictions (torch.Tensor): Predicted values, shape (N, T)
        labels (torch.Tensor): Ground truth values, shape (N, T)
        metrics (list, optional): Evaluation Metrics. Defaults to ['MAE', 'RMSE', 'MAPE', 'Pearson', 'SNR', 'BA'].
        label_type (str, optional): Label Type. Defaults to "diff_norm".
        evaluation_method (str, optional): Evaluation Method . Defaults to "FFT". Can be "ACF" or "FFT"
    """    
    predict_hr_res_all = []
    gt_hr_res_all = []
    SNR_all = []
    
    # turn metrics into all lower case
    metrics = [metric.lower() for metric in metrics]
    
    batch_num = predictions.shape[0]
    logger.info(f"pre {predictions.shape}, labels {labels.shape}")
    logger.info(f"Batch Num: {batch_num}")
    assert batch_num == labels.shape[0]
    
    
    for batch_idx in tqdm(range(batch_num)):
        predict_hr = predictions[batch_idx]
        gt_hr = labels[batch_idx]
        
        # turn to numpy
        # predict_hr = predict_hr.cpu().numpy()
        # gt_hr = gt_hr.cpu().numpy()
        predict_hr = predict_hr.cpu().numpy()
        gt_hr = gt_hr.cpu().numpy()
        # print(f"Predict HR: {predict_hr}")
        # if label_process == "diff_norm":
        #     predict_hr = np.cumsum(predict_hr)
        #     gt_hr = np.cumsum(gt_hr)
            
        # predict_hr = _detrend(predict_hr, 100)
        # gt_hr = _detrend(gt_hr, 100)
        
        # predict_hr = savgol_filter(predict_hr, 5, 2)
        # gt_hr = savgol_filter(gt_hr, 5, 2)
        
         # interpolate the HR signal to 100 Hz
        print(f"Predict HR: {predict_hr.shape}, GT HR: {gt_hr.shape}")
        new_fs = fs
        new_t = np.arange(0, len(predict_hr) / fs, 1 / new_fs)
        predict_hr = scipy.signal.resample(predict_hr, len(new_t))
        gt_hr = scipy.signal.resample(gt_hr, len(new_t))
        
        
        if use_bandpass:
            sos = butter(4, [1, 2.5], 'bandpass', fs=new_fs, output='sos') #![0.8, 2.5]
            predict_hr = sosfiltfilt(sos, predict_hr)
            gt_hr = sosfiltfilt(sos, gt_hr)
        
        if tf_writer is not None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            ax.plot(new_t, predict_hr, label="Predicted HR")
            ax.plot(new_t, gt_hr, label="GT HR")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("HR (bpm)")
            ax.legend()
            tf_writer.add_figure(f"HR Comparison", fig, global_step=batch_idx)
       
        if evaluation_method == "FFT":
            predict_hr_res = _calculate_fft_hr(predict_hr, fs=new_fs)
            gt_hr_res = _calculate_fft_hr(gt_hr, fs=new_fs)
        elif evaluation_method == "nk":
            predict_hr_res = _calculate_nk_hr(predict_hr, fs=new_fs, label_type=label_type)
            gt_hr_res = _calculate_nk_hr(gt_hr, fs=new_fs, label_type=label_type)
        elif evaluation_method == "hp":
            predict_hr_res = _calculate_hp_hr(predict_hr, fs=new_fs)
            gt_hr_res = _calculate_hp_hr(gt_hr, fs=new_fs)
            
        logger.debug(f"Predicted HR: {predict_hr_res}, GT HR: {gt_hr_res}")
        
        SNR = _calculate_SNR(predict_hr, gt_hr_res, fs=new_fs)
        predict_hr_res_all.append(predict_hr_res)
        gt_hr_res_all.append(gt_hr_res)
        SNR_all.append(SNR)
    
    predict_hr_res_all = np.array(predict_hr_res_all)
    gt_hr_res_all = np.array(gt_hr_res_all)
    SNR_all = np.array(SNR_all)
    
    # clear NaN values for both predicted and ground truth HR
    # if one of the values is NaN, remove both values
    nan_idx = np.isnan(predict_hr_res_all) | np.isnan(gt_hr_res_all)
    predict_hr_res_all = predict_hr_res_all[~nan_idx]
    gt_hr_res_all = gt_hr_res_all[~nan_idx]
    assert predict_hr_res_all.shape[0] == gt_hr_res_all.shape[0]
    
    if use_hampel:
        from hampel import hampel
        predict_hr_res_all = hampel(predict_hr_res_all, 5)
        gt_hr_res_all = hampel(gt_hr_res_all, 5)
        predict_hr_res_all = predict_hr_res_all.filtered_data
        gt_hr_res_all = gt_hr_res_all.filtered_data
        
    if tf_writer is not None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(predict_hr_res_all, label="Predicted HR")
        ax.plot(gt_hr_res_all, label="GT HR")
        ax.set_xlabel("Batch Index")
        ax.set_ylabel("HR (bpm)")
        ax.legend()
        tf_writer.add_figure(f"HR Comparison", fig, global_step=batch_num+1)
    
    print(f"Predicted HR: {predict_hr_res_all}")
    print(f"GT HR: {gt_hr_res_all}")
    evaluation_dict = {}
    for eval_metric in metrics:
        evaluation_dict[eval_metric] = {}
        if eval_metric == "mae":
            mae = np.mean(np.abs(predict_hr_res_all - gt_hr_res_all))
            mae_standard_error = np.std(np.abs(predict_hr_res_all - gt_hr_res_all)) / np.sqrt(batch_num)
            evaluation_dict[eval_metric]["value"] = mae
            evaluation_dict[eval_metric]["standard_error"] = mae_standard_error
        elif eval_metric == "rmse":
            rmse = np.sqrt(np.mean((predict_hr_res_all - gt_hr_res_all) ** 2))
            rmse_standard_error = np.std((predict_hr_res_all - gt_hr_res_all) ** 2) / np.sqrt(batch_num)
            evaluation_dict[eval_metric]["value"] = rmse
            evaluation_dict[eval_metric]["standard_error"] = rmse_standard_error
        elif eval_metric == "mape":
            mape = np.mean(np.abs((predict_hr_res_all - gt_hr_res_all) / gt_hr_res_all))
            mape_standard_error = np.std(np.abs((predict_hr_res_all - gt_hr_res_all) / gt_hr_res_all)) / np.sqrt(batch_num)
            evaluation_dict[eval_metric]["value"] = mape
            evaluation_dict[eval_metric]["standard_error"] = mape_standard_error
        
        elif eval_metric == "pearson":
            pearson = np.corrcoef(predict_hr_res_all, gt_hr_res_all)[0, 1]
            pearson_standard_error = np.sqrt((1 - pearson ** 2) / (batch_num - 2))
            evaluation_dict[eval_metric]["value"] = pearson
            evaluation_dict[eval_metric]["standard_error"] = pearson_standard_error
        elif eval_metric == "snr":
            snr = np.mean(SNR_all)
            snr_standard_error = np.std(SNR_all) / np.sqrt(batch_num)
            evaluation_dict[eval_metric]["value"] = snr
            evaluation_dict[eval_metric]["standard_error"] = snr_standard_error
            
    return evaluation_dict
    
    