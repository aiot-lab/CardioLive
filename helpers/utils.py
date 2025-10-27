import torch
import numpy as np
import random
from loguru import logger
import os
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logger.warning("wandb not available. Install it with: pip install wandb")



def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False # 
    torch.backends.cudnn.deterministic = True 


class DictToObject:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, dict):
                self.__dict__[key] = DictToObject(value)
            else:
                self.__dict__[key] = value

def convert_config_to_object(config_class):
    config_dict = {attr: getattr(config_class, attr) for attr in dir(config_class) if not attr.startswith("__")}
    return DictToObject(config_dict)

def get_idx(log_dir):
    idx = 0
    max_idx = -1
    folder = os.listdir(log_dir)
    for f in folder:
        if os.path.isdir(os.path.join(log_dir, f)):
            idx = int(f.split("_")[0])
            if idx > max_idx:
                max_idx = idx
    idx = max_idx + 1 
    return idx

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

class EarlyStopping:
    def __init__(self, patience=7, delta=0):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                           Default: 0
        """
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss + self.delta:
            self.counter += 1
            logger.info(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
            
def save_checkpoint(exp_dir, state, epoch, is_best):
    ckpt_root = os.path.join(exp_dir, 'ckpt')
    os.makedirs(ckpt_root, exist_ok=True)
    filename = os.path.join(ckpt_root, f"{epoch}_epoch_ckpt.pth.tar")
    # torch.save(state, filename)
    best_filename = os.path.join(ckpt_root, 'best.pth.tar')
    if is_best:
        
        torch.save(state, best_filename)
    return best_filename

def make_table(eval_metrics):
    from rich.table import Table
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_column("Standard Error")

    for metric, values in eval_metrics.items():
        table.add_row(metric, str(values["value"]), str(values["standard_error"]))
    return table

def logger_gradients(model: torch.nn.Module, tf_writer, epoch):
    for name, param in model.named_parameters():
       if param.requires_grad and param.grad is not None:
           tf_writer.add_histogram(f"grad/{name}", param.grad, epoch)

def logger_weights(model: torch.nn.Module, tf_writer, epoch):
    for name, param in model.named_parameters():
       if param.requires_grad:
           tf_writer.add_histogram(f"weight/{name}", param, epoch)

# >>>>>>>>>>> Define the hook function <<<<<<<<<<<<
# def logger_output_range(tf_writer, epoch):
#     def hook(module, input, output):
#         output = output.detach().cpu().numpy()
#         module_name = module.__class__.__name__   
#         tf_writer.add_scalars(f'Layer/{module_name}',
#                         {'min': output.min().item(),
#                             'max': output.max().item()},
#                         epoch)
#         tf_writer.add_histogram(f'Layer/{module_name}', output, epoch)     
#     return hook


# all in one folder, to avoid subfolder
# def logger_output_range(tf_writer, epoch):
#     def hook(module, input, output):
#         output = output.detach().cpu().numpy()
#         module_name = module.__class__.__name__.replace('.', '_')
#         tf_writer.add_scalars(f'Layer_output/{module_name}',
#                               {'min': output.min().item(),
#                                'max': output.max().item()},
#                               epoch)
#         tf_writer.add_histogram(f'Layer_output/{module_name}', output, epoch)
#     return hook
# def logger_output_range(tf_writer, global_step):
#     def hook(module, input, output):
#         output = output.detach().cpu().numpy()
#         module_name = module.__class__.__name__
#         tf_writer.add_scalars(f'Layer/{module_name}',
#                         {'min': output.min().item(),
#                             'max': output.max().item()},
#                         global_step)
#         tf_writer.add_histogram(f'Layer/{module_name}', output, global_step)
#     return hook

def logger_output_range(tf_writer, epoch, log_freq=10):
    def hook(module, input, output):
        if epoch % log_freq == 0:
            module_name = module.__class__.__name__.replace('.', '_')
            tf_writer.add_scalars(f'Layer_output/{module_name}',
                                  {'min': output.min().item(),
                                   'max': output.max().item()},
                                  epoch)
    return hook

def normalize_image(x):
    x = x - x.min()
    x = x / x.max()
    x = (x * 255).astype(np.uint8)
    return x    

class GlobalStepTracker:
    def __init__(self):
        self.step = 0

    def increment(self):
        self.step += 1

    def get_step(self):
        return self.step

class UnifiedLogger:
    """A unified logger that writes to both TensorBoard and wandb"""
    
    def __init__(self, tf_writer, use_wandb=True, wandb_project=None, wandb_config=None, wandb_name=None):
        self.tf_writer = tf_writer
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self._global_step = 0  # Global step counter for wandb
        
        if self.use_wandb:
            if wandb_project is None:
                wandb_project = "va-vital-experiments"
            
            wandb.init(
                project=wandb_project,
                config=wandb_config,
                name=wandb_name,
                reinit=True
            )
            logger.info(f"wandb initialized with project: {wandb_project}")
        else:
            logger.info("wandb logging disabled")
    
    def _get_wandb_step(self, tensorboard_step):
        """Get appropriate step for wandb logging"""
        if tensorboard_step is None:
            return None
            
        # Use a mapping strategy to handle non-monotonic tensorboard steps
        # We'll use the tensorboard step as is for most metrics, but handle conflicts differently
        if not hasattr(self, '_last_wandb_step'):
            self._last_wandb_step = -1
            
        # If the tensorboard step is smaller than our last step, increment our global counter
        if tensorboard_step <= self._last_wandb_step:
            self._global_step += 1
            wandb_step = self._global_step
        else:
            wandb_step = tensorboard_step
            
        self._last_wandb_step = max(self._last_wandb_step, wandb_step)
        return wandb_step
    
    def add_scalar(self, tag, value, step):
        """Log scalar values to both TensorBoard and wandb"""
        if self.tf_writer:
            self.tf_writer.add_scalar(tag, value, step)
        
        if self.use_wandb:
            # Convert tag to wandb format (replace '/' with '_')
            wandb_key = tag.replace('/', '_')
            wandb_step = self._get_wandb_step(step)
            wandb.log({wandb_key: value}, step=wandb_step)
    
    def add_scalars(self, main_tag, tag_scalar_dict, step):
        """Log multiple scalar values to both TensorBoard and wandb"""
        if self.tf_writer:
            self.tf_writer.add_scalars(main_tag, tag_scalar_dict, step)
        
        if self.use_wandb:
            wandb_dict = {}
            for tag, value in tag_scalar_dict.items():
                wandb_key = f"{main_tag}_{tag}".replace('/', '_')
                wandb_dict[wandb_key] = value
            wandb_step = self._get_wandb_step(step)
            wandb.log(wandb_dict, step=wandb_step)
    
    def add_figure(self, tag, figure, step=None, global_step=None, close=True):
        """Log matplotlib figures to both TensorBoard and wandb"""
        # Handle both 'step' and 'global_step' parameters for compatibility
        actual_step = step if step is not None else global_step
        
        if self.tf_writer:
            if global_step is not None:
                self.tf_writer.add_figure(tag, figure, global_step, close=False)
            else:
                self.tf_writer.add_figure(tag, figure, actual_step, close=False)
        
        if self.use_wandb and actual_step is not None:
            wandb_key = tag.replace('/', '_')
            wandb_step = self._get_wandb_step(actual_step)
            wandb.log({wandb_key: wandb.Image(figure)}, step=wandb_step)
        
        if close:
            import matplotlib.pyplot as plt
            plt.close(figure)
    
    def add_images(self, tag, img_tensor, step=None, global_step=None, **kwargs):
        """Log images to both TensorBoard and wandb"""
        # Handle both 'step' and 'global_step' parameters for compatibility
        actual_step = step if step is not None else global_step
        
        if self.tf_writer:
            if global_step is not None:
                self.tf_writer.add_images(tag, img_tensor, global_step, **kwargs)
            else:
                self.tf_writer.add_images(tag, img_tensor, actual_step, **kwargs)
        
        if self.use_wandb:
            wandb_key = tag.replace('/', '_')
            # Convert tensor to numpy and ensure correct format
            if hasattr(img_tensor, 'cpu'):
                images = img_tensor.cpu().numpy()
            else:
                images = img_tensor
            
            # Handle different image tensor formats
            if len(images.shape) == 4:  # [N, C, H, W]
                images_list = []
                for i in range(min(16, images.shape[0])):  # Log up to 16 images
                    img = images[i]
                    if img.shape[0] == 3:  # RGB
                        img = np.transpose(img, (1, 2, 0))
                    elif img.shape[0] == 1:  # Grayscale
                        img = img[0]
                    images_list.append(wandb.Image(img))
                
                wandb_step = self._get_wandb_step(actual_step) if actual_step is not None else None
                wandb.log({wandb_key: images_list}, step=wandb_step)
    
    def add_histogram(self, tag, values, step=None, global_step=None, bins=30):
        """Log histograms to both TensorBoard and wandb"""
        # Handle both 'step' and 'global_step' parameters for compatibility
        actual_step = step if step is not None else global_step
        
        if self.tf_writer:
            if global_step is not None:
                self.tf_writer.add_histogram(tag, values, global_step)
            else:
                self.tf_writer.add_histogram(tag, values, actual_step)
        
        if self.use_wandb:
            if hasattr(values, 'cpu'):
                values_np = values.cpu().numpy()
            else:
                values_np = values
            
            wandb_key = tag.replace('/', '_')
            wandb_step = self._get_wandb_step(actual_step) if actual_step is not None else None
            wandb.log({wandb_key: wandb.Histogram(values_np, num_bins=bins)}, step=wandb_step)
    
    def log_model(self, model):
        """Log model architecture to wandb"""
        if self.use_wandb:
            wandb.watch(model, log='all', log_freq=100)
    
    def log_config(self, config):
        """Log configuration to wandb"""
        if self.use_wandb:
            # Convert config object to dict if needed
            if hasattr(config, '__dict__'):
                config_dict = config.__dict__
            else:
                config_dict = config
            wandb.config.update(config_dict)
    
    def flush(self):
        """Flush both loggers"""
        if self.tf_writer:
            self.tf_writer.flush()
        # wandb automatically syncs, no manual flush needed
    
    def close(self):
        """Close both loggers"""
        if self.tf_writer:
            self.tf_writer.close()
        
        if self.use_wandb:
            wandb.finish()