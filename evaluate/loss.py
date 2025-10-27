import torch
import torch.nn as nn 
import torch.nn.functional as F
# from evaluate.softdtw.soft_dtw_cuda import SoftDTW
from scipy.signal import butter, sosfiltfilt
from evaluate.evaluate_metric import _calculate_fft_hr
from loguru import logger
import neurokit2 as nk

import math

from torch.autograd import Variable
import numpy as np

from baseline.RhythmFormer.evaluation.post_process import calculate_hr , calculate_psd

def smooth_min(a, gamma=0.1):
    """
    Smooth approximation to the minimum function.
    a: Tensor of accumulated costs of shape (batch_size, sequence_length, sequence_length)
    gamma: Temperature parameter for smoothMin
    """
    min_val, _ = torch.min(a, dim=-1, keepdim=True)
    a_exp = torch.exp((min_val - a) / gamma)
    smooth_min_val = min_val - gamma * torch.log(torch.sum(a_exp, dim=-1, keepdim=True))
    return smooth_min_val.squeeze(-1)

def compute_cost_matrix(x, y, beta=0.1):
    """
    Computes the pairwise cost matrix using negative log probabilities.
    x, y: Input sequences of embeddings with shapes (batch_size, sequence_length, embedding_dim)
    beta: Temperature parameter for the softmax operation
    """
    sim_matrix = torch.bmm(x, y.transpose(1, 2))  # Batch matrix multiplication to compute similarities
    cost_matrix = -F.log_softmax(sim_matrix / beta, dim=-1)
    return cost_matrix

def smooth_dtw(cost_matrix, gamma=0.1):
    """
    Computes the smooth dynamic time warping cost.
    cost_matrix: Pairwise cost matrix of shape (batch_size, sequence_length_x, sequence_length_y)
    gamma: Temperature parameter for smoothMin
    """
    batch_size, M, N = cost_matrix.shape
    R = torch.full((batch_size, M + 1, N + 1), float('inf')).to(cost_matrix.device)
    R[:, 0, 0] = 0
    
    for i in range(1, M + 1):
        for j in range(1, N + 1):
            r_ij = R[:, i - 1:i, j - 1:j + 1]
            R[:, i, j] = cost_matrix[:, i - 1, j - 1] + smooth_min(r_ij, gamma=gamma)
            
    return R[:, -1, -1]  # Final accumulated cost

def alignment_loss(x, y, gamma=0.1, beta=0.1):
    """
    Computes the alignment loss for two sequences of embeddings.
    x, y: Input sequences of embeddings with shapes (batch_size, sequence_length, embedding_dim)
    gamma, beta: Temperature parameters
    """
    cost_matrix = compute_cost_matrix(x, y, beta=beta)
    loss = smooth_dtw(cost_matrix, gamma=gamma)
    return torch.mean(loss)  # Average loss over the batch




class PhysFormer_Loss(nn.Module): 
    def __init__(self):
        super(PhysFormer_Loss,self).__init__()
        self.criterion_Pearson = Neg_Pearson()

    def forward(self, pred_ppg, labels , epoch , FS , diff_flag):       
        loss_rPPG = self.criterion_Pearson(pred_ppg.view(1,-1) , labels.view(1,-1))
        loss_CE , loss_distribution_kl = TorchLossComputer.Frequency_loss(pred_ppg.squeeze(-1),  labels.squeeze(-1) , diff_flag = diff_flag , Fs = FS, std=1.0)
        if torch.isnan(loss_rPPG) : 
           loss_rPPG = 0
        if epoch >30:
            a = 1.0
            b = 5.0
        else:
            a = 1.0
            b = 1.0*math.pow(5.0, epoch/30.0)

        loss = a * loss_rPPG + b * (loss_distribution_kl + loss_CE)
        return loss

def get_R_peaks(ecg_gt, fs=130):
    try:
        _, info = nk.ecg_peaks(ecg_gt, sampling_rate=fs)
    except Exception as e:
        return []
    # Extract the peaks
    r_peaks = info["ECG_R_Peaks"]
    return r_peaks

class RPeakWeightedMSELoss(nn.Module):
    def __init__(self, peak_weight=5.0, window_size = 5):
        super(RPeakWeightedMSELoss, self).__init__()
        self.peak_weight = peak_weight
        self.window_size = window_size
        self.mse_loss = nn.MSELoss(reduction="none")
    
    def forward(self, y_pred, y_true):
        y_true_np = y_true.cpu().detach().numpy()
        r_peak_indices_batch = []
        for ecg_gt in y_true_np:
            try:
                r_peak_indices = get_R_peaks(ecg_gt)
            except Exception as e:
                return self.mse_loss(y_pred, y_true).mean()
            r_peak_indices_batch.append(r_peak_indices) 
        if len(r_peak_indices_batch) == 0:
            # use MSE loss if no R-peaks are found
            return self.mse_loss(y_pred, y_true).mean()
        weights = torch.ones_like(y_true)
        for i, r_peak_indices in enumerate(r_peak_indices_batch):
            for r_peak_index in r_peak_indices:
                start = max(0, r_peak_index - self.window_size)
                end = min(y_true.shape[1], r_peak_index + self.window_size)
                weights[i, start:end] = self.peak_weight
        loss = self.mse_loss(y_pred, y_true)
        weighted_loss = loss * weights  
        return torch.mean(weighted_loss)
        
        
        
    


class MSELoss(nn.Module):
    def __init__(self):
        super(MSELoss, self).__init__()
        
    def forward(self, outputs, targets):
        mse_loss = F.mse_loss(outputs, targets, reduction='mean')
        
        outputs_norm = F.normalize(outputs, p=2, dim=1)
        targets_norm = F.normalize(targets, p=2, dim=1)
        cosine_similarity = F.cosine_similarity(outputs_norm, targets_norm)
        cosine_loss = 1 - cosine_similarity
        cosine_loss = torch.mean(cosine_loss)
        
        # Frequency domain loss - Mean Squared Error in frequency domain
        outputs_fft = torch.fft.rfft(outputs)
        targets_fft = torch.fft.rfft(targets)
        # You might want to focus on the magnitude of the FFT, which is typically
        # what matters for frequency analysis in many applications.
        frequency_loss = F.mse_loss(outputs_fft.abs(), targets_fft.abs(), reduction='mean')
        
        return mse_loss, mse_loss, cosine_loss, frequency_loss

class CombinedFocalSimilarityFrequencyLoss(nn.Module):
    def __init__(self, alpha=0.25, 
                        gamma=2.0, 
                        similarity_weight=0.5, 
                        frequency_weight=0.5, 
                        focal_weight=0.5,
                        use_bandpass=False,
                        fs=30):
        super(CombinedFocalSimilarityFrequencyLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.similarity_weight = similarity_weight
        self.frequency_weight = frequency_weight
        self.focal_weight = focal_weight
        self.use_bandpass = use_bandpass
        self.fs = fs

    def forward(self, outputs, targets):
        # Time domain loss - Focal loss with cosine similarity
        
        mse_loss = F.mse_loss(outputs, targets, reduction='none')
        focal_modulation = self.alpha * ((1 - torch.exp(-mse_loss)) ** self.gamma)
        focal_loss = torch.mean(focal_modulation * mse_loss)
        
        outputs_norm = F.normalize(outputs, p=2, dim=1)
        targets_norm = F.normalize(targets, p=2, dim=1)
        cosine_similarity = F.cosine_similarity(outputs_norm, targets_norm)
        cosine_loss = 1 - cosine_similarity
        cosine_loss = torch.mean(cosine_loss)
        
        # Frequency domain loss - Mean Squared Error in frequency domain
        # First, we perform Bandpass filtering to remove noise and retain the signal
        # Then, we calculate the FFT of the signal and compare the magnitudes
        
        # Filter the signals
        # if self.use_bandpass:
        #     device = outputs.device
        #     sos = butter(4, [0.7, 3], 'bandpass', fs=self.fs, output='sos')
        #     outputs = sosfiltfilt(sos, outputs.cpu().detach().numpy(), axis=-1)
        #     targets = sosfiltfilt(sos, targets.cpu().detach().numpy(), axis=-1)
            
        #     outputs_hr = []
        #     targets_hr = []
        #     for batch in range(outputs.shape[0]):
        #         outputs_hr.append(_calculate_fft_hr(outputs[batch], self.fs))
        #         targets_hr.append(_calculate_fft_hr(targets[batch], self.fs))
        #     outputs_hr = torch.as_tensor(outputs_hr).to(device)
        #     targets_hr = torch.as_tensor(targets_hr).to(device)
        #     frequency_loss = F.mse_loss(outputs_hr, targets_hr, reduction='mean')
        # else:
        outputs_fft = torch.fft.rfft(outputs)
        targets_fft = torch.fft.rfft(targets)
        # You might want to focus on the magnitude of the FFT, which is typically
        # what matters for frequency analysis in many applications.
        frequency_loss = F.mse_loss(outputs_fft.abs(), targets_fft.abs(), reduction='mean')
        
        frequency_loss = frequency_loss.mean()


        # Combine the losses
        combined_loss = (self.focal_weight * focal_loss + 
                         self.similarity_weight * cosine_loss + 
                         self.frequency_weight * frequency_loss)
        
        return combined_loss, focal_loss, cosine_loss, frequency_loss
    
    
class CombinedRPeakFocalSimilarityFrequencyLoss(nn.Module):
    def __init__(self, alpha=0.25, 
                        gamma=2.0, 
                        similarity_weight=0.5, 
                        frequency_weight=0.5, 
                        focal_weight=0.5,
                        peak_loss_weight=0.5, 
                        peak_weight=5.0,
                        peak_window_size=8,
                        fs=130):
        super(CombinedRPeakFocalSimilarityFrequencyLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.similarity_weight = similarity_weight
        self.frequency_weight = frequency_weight
        self.focal_weight = focal_weight
        self.peak_loss_weight = peak_loss_weight
        self.r_peak_loss = RPeakWeightedMSELoss(peak_weight=peak_weight, window_size=peak_window_size)
        self.fs = fs

    def forward(self, outputs, targets):
        # Time domain loss - Focal loss with cosine similarity
        
        mse_loss = F.mse_loss(outputs, targets, reduction='none')
        focal_modulation = self.alpha * ((1 - torch.exp(-mse_loss)) ** self.gamma)
        focal_loss = torch.mean(focal_modulation * mse_loss)
        
        r_peak_loss = self.r_peak_loss(outputs, targets)
        
        outputs_norm = F.normalize(outputs, p=2, dim=1)
        targets_norm = F.normalize(targets, p=2, dim=1)
        cosine_similarity = F.cosine_similarity(outputs_norm, targets_norm)
        cosine_loss = 1 - cosine_similarity
        cosine_loss = torch.mean(cosine_loss)
        
        
        outputs_fft = torch.fft.rfft(outputs)
        targets_fft = torch.fft.rfft(targets)
        # You might want to focus on the magnitude of the FFT, which is typically
        # what matters for frequency analysis in many applications.
        frequency_loss = F.mse_loss(outputs_fft.abs(), targets_fft.abs(), reduction='mean')
        
        frequency_loss = frequency_loss.mean()


        # Combine the losses
        combined_loss = (self.focal_weight * focal_loss + 
                         self.peak_loss_weight * r_peak_loss +
                         self.similarity_weight * cosine_loss + 
                         self.frequency_weight * frequency_loss)
        
        return combined_loss, r_peak_loss, focal_loss, cosine_loss, frequency_loss

class CombinedFocalPearsonFrequencyLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, similarity_weight=0.5, frequency_weight=0.5, focal_weight=0.5):
        super(CombinedFocalPearsonFrequencyLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.similarity_weight = similarity_weight
        self.frequency_weight = frequency_weight
        self.focal_weight = focal_weight

    def forward(self, outputs, targets):
        # Time domain loss - Focal loss with Pearson correlation loss
        mse_loss = F.mse_loss(outputs, targets, reduction='none')
        focal_modulation = self.alpha * ((1 - torch.exp(-mse_loss)) ** self.gamma)
        focal_loss = torch.mean(focal_modulation * mse_loss)
        
        # Calculate Pearson correlation coefficient as a loss
        outputs_mean = outputs - torch.mean(outputs, dim=1, keepdim=True)
        targets_mean = targets - torch.mean(targets, dim=1, keepdim=True)
        
        correlation_numerator = torch.sum(outputs_mean * targets_mean, dim=1)
        correlation_denominator = torch.sqrt(torch.sum(outputs_mean ** 2, dim=1) * torch.sum(targets_mean ** 2, dim=1))
        correlation = correlation_numerator / correlation_denominator
        
        # Handle NaNs from zero division or other numerical issues
        correlation = torch.nan_to_num(correlation, nan=0.0)
        
        pearson_loss = 1 - correlation  # You can also use `-correlation` if you prefer
        pearson_loss = torch.mean(pearson_loss)
        
        # Frequency domain loss - Mean Squared Error in frequency domain
        outputs_fft = torch.fft.rfft(outputs)
        targets_fft = torch.fft.rfft(targets)
        frequency_loss = F.mse_loss(outputs_fft.abs(), targets_fft.abs(), reduction='mean')

        # Combine the losses
        combined_loss = (self.focal_weight * focal_loss + 
                         self.similarity_weight * pearson_loss + 
                         self.frequency_weight * frequency_loss)
        
        return combined_loss, focal_loss, pearson_loss, frequency_loss
    

class CombinedFocalSimilarityDTWLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, similarity_weight=0.5, dtw_weight=0.5, focal_weight=0.5):
        super(CombinedFocalSimilarityDTWLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.similarity_weight = similarity_weight
        self.dtw_weight = dtw_weight
        self.focal_weight = focal_weight
        
        self.sdtw = SoftDTW(gamma=0.1, use_cuda=True)

    def forward(self, outputs, targets):
        # Time domain loss - Focal loss with cosine similarity
        
        mse_loss = F.mse_loss(outputs, targets, reduction='none')
        focal_modulation = self.alpha * ((1 - torch.exp(-mse_loss)) ** self.gamma)
        focal_loss = torch.mean(focal_modulation * mse_loss)
        
        outputs_norm = F.normalize(outputs, p=2, dim=1)
        targets_norm = F.normalize(targets, p=2, dim=1)
        cosine_similarity = F.cosine_similarity(outputs_norm, targets_norm)
        cosine_loss = 1 - cosine_similarity
        cosine_loss = torch.mean(cosine_loss)
        
        # Frequency domain loss - Mean Squared Error in frequency domain
        # First, we perform Bandpass filtering to remove noise and retain the signal
        # Then, we calculate the FFT of the signal and compare the magnitudes
        
        # Filter the signals
        
        
        
        # outputs_fft = torch.fft.rfft(outputs)
        # targets_fft = torch.fft.rfft(targets)
        # # You might want to focus on the magnitude of the FFT, which is typically
        # # what matters for frequency analysis in many applications.
        # frequency_loss = F.mse_loss(outputs_fft.abs(), targets_fft.abs(), reduction='mean')
        
        outputs_ = outputs.unsqueeze(-1)
        targets_ = targets.unsqueeze(-1)
        dtw_loss = self.sdtw(outputs_, targets_)
        dtw_loss = dtw_loss.mean()
        # print(f"dtw_loss.shape: {dtw_loss.shape}")


        # Combine the losses
        combined_loss = (self.focal_weight * focal_loss + 
                         self.similarity_weight * cosine_loss + 
                         self.dtw_weight * dtw_loss)
        
        return combined_loss, focal_loss, cosine_loss, dtw_loss
    

class RhythmFormer_Loss(nn.Module): 
    def __init__(self):
        super(RhythmFormer_Loss, self).__init__()
        self.criterion_Pearson = Neg_Pearson()

    def forward(self, pred_ppg, labels, epoch, FS, diff_flag):    
        labels = labels.squeeze()
        loss_time = self.criterion_Pearson(pred_ppg.view(1, -1), labels.view(1, -1))    
        logger.debug(f"[loss] labels: {labels.shape}, pred_ppg: {pred_ppg.shape}")
        loss_CE, loss_distribution_kl = TorchLossComputer.Frequency_loss(pred_ppg.squeeze(-1), labels.squeeze(-1), diff_flag=diff_flag, Fs=FS, std=3.0)
        loss_hr = TorchLossComputer.HR_loss(pred_ppg.squeeze(-1), labels.squeeze(-1), diff_flag=diff_flag, Fs=FS, std=3.0)
        if torch.isnan(loss_time): 
            loss_time = 0

        loss = 0.2 * loss_time + 1.0 * loss_CE + 1.0 * loss_hr
        return loss

class Neg_Pearson(nn.Module):
    def __init__(self):
        super(Neg_Pearson, self).__init__()

    def forward(self, preds, labels):
        loss = 0
        for i in range(preds.shape[0]):
            sum_x = torch.sum(preds[i])
            sum_y = torch.sum(labels[i])
            sum_xy = torch.sum(preds[i] * labels[i])
            sum_x2 = torch.sum(preds[i] ** 2)
            sum_y2 = torch.sum(labels[i] ** 2)
            N = preds.shape[1]
            pearson = (N * sum_xy - sum_x * sum_y) / (torch.sqrt((N * sum_x2 - sum_x ** 2) * (N * sum_y2 - sum_y ** 2)))
            loss += 1 - pearson
        loss = loss / preds.shape[0]
        return loss
    

class TorchLossComputer(object):
    @staticmethod
    def compute_complex_absolute_given_k(output, k, N):
        two_pi_n_over_N = Variable(2 * math.pi * torch.arange(0, N, dtype=torch.float), requires_grad=True) / N
        hanning = Variable(torch.from_numpy(np.hanning(N)).type(torch.FloatTensor), requires_grad=True).view(1, -1)

        k = k.type(torch.FloatTensor).cuda()
        two_pi_n_over_N = two_pi_n_over_N.cuda()
        hanning = hanning.cuda()
            
        output = output.view(1, -1) * hanning
        output = output.view(1, 1, -1).type(torch.cuda.FloatTensor)
        k = k.view(1, -1, 1)
        two_pi_n_over_N = two_pi_n_over_N.view(1, 1, -1)
        complex_absolute = torch.sum(output * torch.sin(k * two_pi_n_over_N), dim=-1) ** 2 \
                           + torch.sum(output * torch.cos(k * two_pi_n_over_N), dim=-1) ** 2

        return complex_absolute

    @staticmethod
    def complex_absolute(output, Fs, bpm_range=None):
        output = output.view(1, -1)

        N = output.size()[1]

        unit_per_hz = Fs / N
        feasible_bpm = bpm_range / 60.0
        k = feasible_bpm / unit_per_hz
        
        # only calculate feasible PSD range [0.7,4]Hz
        complex_absolute = TorchLossComputer.compute_complex_absolute_given_k(output, k, N)

        return (1.0 / complex_absolute.sum()) * complex_absolute	# Analogous Softmax operator
        
        
    @staticmethod
    def cross_entropy_power_spectrum_loss(inputs, target, Fs):
        inputs = inputs.view(1, -1)
        target = target.view(1, -1)
        bpm_range = torch.arange(40, 180, dtype=torch.float).cuda()
        #bpm_range = torch.arange(40, 260, dtype=torch.float).cuda()

        complex_absolute = TorchLossComputer.complex_absolute(inputs, Fs, bpm_range)

        whole_max_val, whole_max_idx = complex_absolute.view(-1).max(0)
        whole_max_idx = whole_max_idx.type(torch.float)
        
        #pdb.set_trace()

        #return F.cross_entropy(complex_absolute, target.view((1)).type(torch.long)).view(1),  (target.item() - whole_max_idx.item()) ** 2
        return F.cross_entropy(complex_absolute, target.view((1)).type(torch.long)),  torch.abs(target[0] - whole_max_idx)

    # @staticmethod
    # def cross_entropy_power_spectrum_focal_loss(inputs, target, Fs, gamma):
    #     inputs = inputs.view(1, -1)
    #     target = target.view(1, -1)
    #     bpm_range = torch.arange(40, 180, dtype=torch.float).cuda()
    #     #bpm_range = torch.arange(40, 260, dtype=torch.float).cuda()

    #     complex_absolute = TorchLossComputer.complex_absolute(inputs, Fs, bpm_range)

    #     whole_max_val, whole_max_idx = complex_absolute.view(-1).max(0)
    #     whole_max_idx = whole_max_idx.type(torch.float)
        
    #     #pdb.set_trace()
    #     criterion = FocalLoss(gamma=gamma)

    #     #return F.cross_entropy(complex_absolute, target.view((1)).type(torch.long)).view(1),  (target.item() - whole_max_idx.item()) ** 2
    #     return criterion(complex_absolute, target.view((1)).type(torch.long)),  torch.abs(target[0] - whole_max_idx)

        
    @staticmethod
    def cross_entropy_power_spectrum_forward_pred(inputs, Fs):
        inputs = inputs.view(1, -1)
        bpm_range = torch.arange(40, 190, dtype=torch.float).cuda()
        #bpm_range = torch.arange(40, 180, dtype=torch.float).cuda()
        #bpm_range = torch.arange(40, 260, dtype=torch.float).cuda()

        complex_absolute = TorchLossComputer.complex_absolute(inputs, Fs, bpm_range)

        whole_max_val, whole_max_idx = complex_absolute.view(-1).max(0)
        whole_max_idx = whole_max_idx.type(torch.float)

        return whole_max_idx
    
    @staticmethod
    def Frequency_loss(inputs, target, diff_flag , Fs, std):
        hr_pred, hr_gt = calculate_hr(inputs.detach().cpu(), target.detach().cpu() , diff_flag = diff_flag , fs=Fs)
        inputs = inputs.view(1, -1)
        target = target.view(1, -1)
        bpm_range = torch.arange(45, 150, dtype=torch.float).to(torch.device('cuda'))
        ca = TorchLossComputer.complex_absolute(inputs, Fs, bpm_range)
        sa = ca/torch.sum(ca)

        target_distribution = [normal_sampling(int(hr_gt), i, std) for i in range(45, 150)]
        target_distribution = [i if i > 1e-15 else 1e-15 for i in target_distribution]
        target_distribution = torch.Tensor(target_distribution).to(torch.device('cuda'))

        hr_gt = torch.tensor(hr_gt-45).view(1).type(torch.long).to(torch.device('cuda'))
        return F.cross_entropy(ca, hr_gt) , kl_loss(sa , target_distribution)
    
    @staticmethod
    def HR_loss(inputs, target,  diff_flag , Fs, std):
        psd_pred, psd_gt = calculate_psd(inputs.detach().cpu(), target.detach().cpu() , diff_flag = diff_flag , fs=Fs)
        pred_distribution = [normal_sampling(np.argmax(psd_pred), i, std) for i in range(psd_pred.size)]
        pred_distribution = [i if i > 1e-15 else 1e-15 for i in pred_distribution]
        pred_distribution = torch.Tensor(pred_distribution).to(torch.device('cuda'))
        target_distribution = [normal_sampling(np.argmax(psd_gt), i, std) for i in range(psd_gt.size)]
        target_distribution = [i if i > 1e-15 else 1e-15 for i in target_distribution]
        target_distribution = torch.Tensor(target_distribution).to(torch.device('cuda'))
        return kl_loss(pred_distribution , target_distribution)
    
def normal_sampling(mean, label_k, std):
    return math.exp(-(label_k-mean)**2/(2*std**2))/(math.sqrt(2*math.pi)*std)

def kl_loss(inputs, labels):
    criterion = nn.KLDivLoss(reduce=False)
    outputs = torch.log(inputs)
    loss = criterion(outputs, labels)
    #loss = loss.sum()/loss.shape[0]
    loss = loss.sum()
    return loss