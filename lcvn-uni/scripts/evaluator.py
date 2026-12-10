import re
import torch
import torch.nn.functional as F
import torch.hub
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import to_tensor, resize
import lpips
from dreamsim import dreamsim
from pytorch_msssim import ssim
from torchmetrics.image.fid import FrechetInceptionDistance

from scripts.action_utils import extract_bin_values


class VisualizationEvaluator():
    def __init__(self, bin_step=0.01, **kwargs):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.bin_step = bin_step
        self.lpips_metric = lpips.LPIPS(net='alex').to(self.device).eval()

        hub_cache_dir = torch.hub.get_dir()
        self.dreamsim_metric, _ = dreamsim(pretrained=True, device=self.device, cache_dir=hub_cache_dir)
        self.dreamsim_metric.eval()
        self.fid_metric = FrechetInceptionDistance().to(self.device)

    def _preprocess_image(self, image):
        if isinstance(image, Image.Image):
            image = transforms.ToTensor()(image)

        image = image.float()

        if image.max() > 1.0:
            image = image / 255.0

        while image.dim() > 3:
            image = image.squeeze(0)

        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)

        transform = transforms.Compose([
            transforms.Resize((256, 256), antialias=True),
            lambda x: x.unsqueeze(0)
        ])

        processed_image = transform(image).to(self.device)
        return torch.clamp(processed_image, 0.0, 1.0)

    def _extract_action_vals(self, text_str):
        if "dx:" in text_str and "<dx_" in text_str:
            dx = extract_bin_values(text_str, "dx", self.bin_step)
            dy = extract_bin_values(text_str, "dy", self.bin_step)
            dyaw = extract_bin_values(text_str, "dyaw", self.bin_step)
            return dx, dy, dyaw
        dx = float(text_str.split('dx:')[1].split(',')[0].strip())
        dy = float(text_str.split('dy:')[1].split(',')[0].strip())
        dyaw = float(text_str.split('dyaw:')[1].strip())
        return dx, dy, dyaw

    def evaluate(self, text_preds, gt_data, sketch_preds, section, finish):
        print("=== [Evaluator Debug] ===")
        print(f"Section: {section}")
        print(f"Total examples: {len(gt_data)}")

        def compute_visual_similarity(pred_tensor, gt_tensor):
            device = pred_tensor.device
            if not isinstance(gt_tensor, torch.Tensor):
                gt_tensor = to_tensor(gt_tensor).float()
            while pred_tensor.dim() > 3:
                pred_tensor = pred_tensor.squeeze(0)
            while gt_tensor.dim() > 3:
                gt_tensor = gt_tensor.squeeze(0)

            pred_tensor = resize(pred_tensor, [512, 512], antialias=True)
            if pred_tensor.max() > 1.0:
                pred_tensor = pred_tensor / 255.0
            gt_tensor = resize(gt_tensor, [512, 512], antialias=True)
            if gt_tensor.max() > 1.0:
                gt_tensor = gt_tensor / 255.0

            pred_tensor = torch.clamp(pred_tensor.unsqueeze(0).to(device).float(), 0.0, 1.0)
            gt_tensor = torch.clamp(gt_tensor.unsqueeze(0).to(device).float(), 0.0, 1.0)
            return ssim(pred_tensor, gt_tensor, data_range=1.0, size_average=True).item()

        def compute_psnr(pred_tensor, gt_tensor, data_range=1.0):
            mse = F.mse_loss(pred_tensor, gt_tensor)
            if mse == 0:
                return float('inf')
            return 10 * torch.log10(data_range ** 2 / mse).item()

        num_action_correct = 0
        num_action_total = 0

        train_tasks = [i.get('train_task', None) for i in gt_data]
        label_texts = [i.get('label_text', None) for i in gt_data]
        label_imgs = [i.get('label_imgs', [None])[-1] if i.get('label_imgs') else None for i in gt_data]

        visual_ssim_scores = []
        lpips_scores, dreamsim_scores, psnr_scores = [], [], []
        pred_images_for_fid, gt_images_for_fid = [], []

        for idx, task in enumerate(train_tasks):
            if task in ("action_reasoning", "instruction_navigation"):
                pred_text = text_preds[idx]
                gold_text = label_texts[idx]
                try:
                    gold_is_stop = "stop" in (gold_text or "").lower() and "<dx_" not in (gold_text or "")
                    if gold_is_stop:
                        pred_is_stop = "stop" in (pred_text or "").lower()
                        if pred_is_stop:
                            num_action_correct += 1
                        num_action_total += 1
                    else:
                        pred_vals = self._extract_action_vals(pred_text)
                        gold_vals = self._extract_action_vals(gold_text)
                        if all(abs(p - g) <= t for p, g, t in zip(pred_vals, gold_vals, [0.1, 0.1, 0.2])):
                            num_action_correct += 1
                        num_action_total += 1
                except Exception:
                    num_action_total += 1

            if task in ("single_step_visualization", "instruction_navigation"):
                pred_img_tensor = sketch_preds[idx] if sketch_preds is not None and idx < len(sketch_preds) else None
                gold_img = label_imgs[idx]
                if pred_img_tensor is not None and gold_img is not None:
                    ssim_score = compute_visual_similarity(pred_img_tensor, gold_img)
                    visual_ssim_scores.append(ssim_score)

                    pred_proc = self._preprocess_image(pred_img_tensor)
                    gold_proc = self._preprocess_image(gold_img)
                    pred_neg1_1 = (pred_proc * 2.0) - 1.0
                    gold_neg1_1 = (gold_proc * 2.0) - 1.0

                    with torch.no_grad():
                        psnr_scores.append(compute_psnr(pred_proc, gold_proc))
                        lpips_scores.append(self.lpips_metric(pred_neg1_1, gold_neg1_1).item())
                        dreamsim_scores.append(self.dreamsim_metric(pred_neg1_1, gold_neg1_1).item())

                    pred_images_for_fid.append((pred_proc.squeeze(0) * 255).byte())
                    gt_images_for_fid.append((gold_proc.squeeze(0) * 255).byte())

        metrics = {
            "eval_navigation_simulation_task_acc": num_action_correct / max(num_action_total, 1)
        }
        if visual_ssim_scores:
            metrics["eval_simulation_visualization_ssim"] = sum(visual_ssim_scores) / len(visual_ssim_scores)
            metrics["eval_simulation_visualization_psnr"] = sum(psnr_scores) / len(psnr_scores)
            metrics["eval_simulation_visualization_lpips"] = sum(lpips_scores) / len(lpips_scores)
            metrics["eval_simulation_visualization_dreamsim"] = sum(dreamsim_scores) / len(dreamsim_scores)
        else:
            metrics["eval_simulation_visualization_ssim"] = 0.0

        if len(pred_images_for_fid) >= 2:
            self.fid_metric.reset()
            preds_all = torch.stack(pred_images_for_fid).to(self.device)
            gts_all = torch.stack(gt_images_for_fid).to(self.device)
            self.fid_metric.update(gts_all, real=True)
            self.fid_metric.update(preds_all, real=False)
            metrics["eval_simulation_visualization_fid"] = self.fid_metric.compute().item()
        else:
            metrics["eval_simulation_visualization_fid"] = 0.0

        print("=== [Evaluation Results] ===")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")

        metrics["eval_overall_task_acc"] = metrics["eval_navigation_simulation_task_acc"]
        return metrics
