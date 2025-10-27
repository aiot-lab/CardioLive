import math
import numpy as np

def weighted_loss(current_epoch, 
                  epoch_thres, 
                  total_epoch, 
                  temporal_loss,
                  spectral_loss,
                  alpha_s=0.5, 
                  beta_s=0.001, 
                  exp_beta=250000, 
                  ):
    # compute weighted loss:
    if current_epoch > epoch_thres:
        beta = beta_s * math.pow(exp_beta, epoch_thres / total_epoch)
    else:
        beta = beta_s * math.pow(exp_beta, current_epoch / total_epoch)
    alpha = alpha_s
    
    loss = alpha * (sum(temporal_loss)) + beta * sum(spectral_loss)   
    return loss 


def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def adjust_weights_sigmoid(current_epoch, total_epochs):
    # Epoch thresholds
    transition_start_epoch = 0.10 * total_epochs
    transition_end_epoch = 0.50 * total_epochs

    # Initialize weights
    w_a = 1.0
    w_b_initial = 0.001
    w_b_final = 0.02

    # Sigmoid parameters for smooth transition
    # Calculate the midpoint and scale to control the smoothness
    midpoint = (transition_start_epoch + transition_end_epoch) / 2
    scale = 10 / (transition_end_epoch - transition_start_epoch)  # Adjust this scale to control the steepness

    if current_epoch < transition_start_epoch:
        w_b = w_b_initial
    elif current_epoch < transition_end_epoch:
        # Adjust sigmoid to span the range from w_b_initial to w_b_final
        x = scale * (current_epoch - midpoint)
        w_b = w_b_initial + (sigmoid(x) * (w_b_final - w_b_initial))
    else:
        w_b = w_b_final

    return w_a, w_b

def adjust_weights_sigmoid_inverse(current_epoch, total_epochs):
    transition_start_epoch = 0.10 * total_epochs
    transition_end_epoch = 0.30 * total_epochs  # Ending earlier at 30% of total epochs

    # Sigmoid parameters for smooth transition
    # Calculate the midpoint and scale to control the smoothness
    midpoint = (transition_start_epoch + transition_end_epoch) / 2
    scale = 10 / (transition_end_epoch - transition_start_epoch)

    w_a_initial = 1.0
    w_a_final = 1.5
    w_b_initial = 0.02
    w_b_final = 0.001

    if current_epoch < transition_start_epoch:
        w_b = w_b_initial
        w_a = w_a_initial
    elif current_epoch < transition_end_epoch:
        # Adjust sigmoid to span the range from w_b_final to w_b_initial (inverted)
        x = scale * (current_epoch - midpoint)
        w_b = w_b_final + ((1 - sigmoid(x)) * (w_b_initial - w_b_final))
        w_a = w_a_initial + (sigmoid(x) * (w_a_final - w_a_initial))
    else:
        w_b = w_b_final
        w_a = w_a_final
    return w_a, w_b 

def adjust_weights_sigmoid_wa(current_epoch, total_epochs):
    transition_start_epoch = 0.10 * total_epochs
    transition_end_epoch = 0.30 * total_epochs  # Ending earlier at 30% of total epochs

    # Sigmoid parameters for smooth transition
    # Calculate the midpoint and scale to control the smoothness
    midpoint = (transition_start_epoch + transition_end_epoch) / 2
    scale = 10 / (transition_end_epoch - transition_start_epoch)

    w_a_initial = 1.0
    w_a_final = 1.5
    w_b_initial = 0.02
    w_b_final = 0.001
    w_b = w_b_initial

    if current_epoch < transition_start_epoch:
        w_a = w_a_initial
    elif current_epoch < transition_end_epoch:
        # Adjust sigmoid to span the range from w_b_final to w_b_initial (inverted)
        x = scale * (current_epoch - midpoint)
        w_a = w_a_initial + (sigmoid(x) * (w_a_final - w_a_initial))
    else:
        w_a = w_a_final
    return w_a, w_b 

def compute_weights(epoch, total_epochs=50, turning_point=10, scale=0.3):
    # Compute weights for loss_a and loss_b
    x = scale * (epoch - turning_point)
    w_b = sigmoid(x)
    w_a = 1 - w_b
    return w_a, w_b

def weighted_loss_sigmoid(current_epoch,
                          epoch_thres,
                          total_epoch,
                          temporal_loss,
                          spectral_loss,
                          scale=0.3):
    w_a, w_b = adjust_weights_sigmoid(current_epoch=current_epoch, total_epochs=total_epoch)
    total_loss = w_a * sum(temporal_loss) + w_b * sum(spectral_loss)
    return total_loss

def weighted_loss_sigmoid_inverse(current_epoch,
                                    epoch_thres,
                                    total_epoch,
                                    temporal_loss,
                                    spectral_loss,):
    w_a, w_b = adjust_weights_sigmoid_inverse(current_epoch=current_epoch, total_epochs=total_epoch)
    total_loss = w_a * sum(temporal_loss) + w_b * sum(spectral_loss)
    return total_loss

def weighted_loss_sigmoid_wa(current_epoch,
                              epoch_thres,
                              total_epoch,
                              temporal_loss,
                              spectral_loss,):
    w_a, w_b = adjust_weights_sigmoid_wa(current_epoch=current_epoch, total_epochs=total_epoch)
    total_loss = w_a * sum(temporal_loss) + w_b * sum(spectral_loss)
    return total_loss

# def weighted_loss_sigmoid(current_epoch,s
#                           epoch_thres,
#                           total_epoch,
#                           temporal_loss,
#                           spectral_loss,
#                           scale=0.3):
#     w_a, w_b = compute_weights(epoch=current_epoch, total_epochs=total_epoch, turning_point=epoch_thres, scale=scale)
#     total_loss = w_a * sum(temporal_loss) + w_b * sum(spectral_loss)
#     return total_loss

