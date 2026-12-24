import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# viz
from pytorch_msssim import ssim
import lpips
from dreamsim import dreamsim

_AC_METRICS_PATH = (
    Path(__file__).resolve().parents[2] / "lcvn-ac" / "lcvn_ac" / "utils" / "metrics.py"
)
_spec = importlib.util.spec_from_file_location("_lcvn_ac_metrics", _AC_METRICS_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Unable to load metrics from {_AC_METRICS_PATH}")
_ac_metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ac_metrics)

EPS = _ac_metrics.EPS
GAUSS_W = _ac_metrics.GAUSS_W
GAUSS_X = _ac_metrics.GAUSS_X
SR_MIN_RADIUS = _ac_metrics.SR_MIN_RADIUS
absolute_trajectory_error = _ac_metrics.absolute_trajectory_error
composite_score = _ac_metrics.composite_score
coords_to_evo_traj = _ac_metrics.coords_to_evo_traj
eval_ate_rpe = _ac_metrics.eval_ate_rpe
evaluate_episode_worldnav = _ac_metrics.evaluate_episode_worldnav
full_route_fidelity = _ac_metrics.full_route_fidelity
heading_and_turn_fidelity = _ac_metrics.heading_and_turn_fidelity
integrate_ego_trajectory = _ac_metrics.integrate_ego_trajectory
relative_pose_error = _ac_metrics.relative_pose_error
success_rate = _ac_metrics.success_rate


class ImageMetricsCalculator:
    def __init__(self, device='cuda'):
        print(f"Initializing ImageMetricsCalculator on device: {device}")
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.lpips_metric = lpips.LPIPS(net='alex').to(self.device).eval()
        self.dreamsim_metric, _ = dreamsim(pretrained=True, device=self.device)
        self.dreamsim_metric.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256), antialias=True)
        ])

    def _preprocess(self, image):
        if isinstance(image, Image.Image):
            image = transforms.ToTensor()(image)
        
        while image.dim() > 3:
            image = image.squeeze(0)
            
        image = image.to(self.device).float()
        
        if image.max() > 1.0:
            image = image / 255.0
            
        return self.transform(image).unsqueeze(0)

    @torch.no_grad()
    def calculate(self, pred_image, gt_image):
        pred_tensor_0_1 = self._preprocess(pred_image)
        goal_tensor_0_1 = self._preprocess(gt_image)

        ssim_score = ssim(pred_tensor_0_1, goal_tensor_0_1, data_range=1.0, size_average=True).item()
        mse = F.mse_loss(pred_tensor_0_1, goal_tensor_0_1)
        psnr_score = 10 * torch.log10(1.0 / mse).item() if mse > 0 else float('inf')

        pred_tensor_neg1_1 = (pred_tensor_0_1 * 2) - 1
        goal_tensor_neg1_1 = (goal_tensor_0_1 * 2) - 1

        lpips_score = self.lpips_metric(pred_tensor_neg1_1, goal_tensor_neg1_1).item()
        dreamsim_score = self.dreamsim_metric(pred_tensor_neg1_1, goal_tensor_neg1_1).item()

        return {
            'psnr': psnr_score,
            'ssim': ssim_score,
            'lpips': lpips_score,
            'dreamsim': dreamsim_score
        }