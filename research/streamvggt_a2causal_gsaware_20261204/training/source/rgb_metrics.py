"""Controlled RGB comparison using identical render/GT, exact native uint8 cast."""
import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio,StructuralSimilarityIndexMeasure
from torchmetrics.functional.image import structural_similarity_index_measure


def native_uint8(x):
    # Match Visualizer.visualize_recon_image: float32 *255, astype(uint8),
    # lossless PNG decode. Deliberately do not add clamping or rounding.
    return (x.detach().cpu().numpy()*255).astype(np.uint8)


class RGBScorer:
    def __init__(self,device):
        self.psnr=PeakSignalNoiseRatio(sync_on_compute=False).to(device)
        self.ssim=StructuralSimilarityIndexMeasure(sync_on_compute=False).to(device)
        self.psnr_fixed=PeakSignalNoiseRatio(data_range=1.,sync_on_compute=False).to(device)
        self.ssim_fixed=StructuralSimilarityIndexMeasure(data_range=1.,sync_on_compute=False).to(device)

    def frame(self,raw,truth,frame):
        rgb=raw.clamp(0,1)
        mse=(rgb-truth).square().mean()
        u8=native_uint8(raw);g8=native_uint8(truth)
        q=torch.from_numpy(u8.astype(np.float32)/255.).to(raw.device)[None]
        g=torch.from_numpy(g8.astype(np.float32)/255.).to(raw.device)[None]
        return dict(frame=frame,psnr=float(-10*mse.clamp_min(1e-12).log10()),
            ssim=float(structural_similarity_index_measure(rgb[None],truth[None],data_range=1.)),
            png_fixed1_psnr=float(self.psnr_fixed(q,g)),png_fixed1_ssim=float(self.ssim_fixed(q,g)),
            png_original_default_psnr=float(self.psnr(q,g)),png_original_default_ssim=float(self.ssim(q,g)),
            raw_outside_01_pixels=int(((raw<0)|(raw>1)).sum()),
            gt_min=float(truth.min()),gt_max=float(truth.max()))
