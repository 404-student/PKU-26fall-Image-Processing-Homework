#-*-coding:GBK -*-
from functools import lru_cache
from io import BytesIO
from typing import Any, Optional, Tuple, List
import numpy as np
import gradio as gr
import cv2
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from IPython.display import HTML
from PIL import Image
from pathlib import Path
import csv

def rgb2hls_opencv(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    vmax = np.max(img, axis=-1)
    vmin = np.min(img, axis=-1)
    d = vmax - vmin
    l = (vmax + vmin) / 2
    denom = np.where(l <= 0.5, vmax + vmin, 2.0 - vmax - vmin)
    s = np.divide(d, denom, out=np.zeros_like(vmax), where=(d>0))
    safe = np.where(d > 0, d, 1.0)
    hr = ((g - b) / safe) % 6.0
    hg = (b - r) / safe + 2.0
    hb = (r - g) / safe + 4.0
    is_r = (vmax == r) & (d > 0)
    is_g = (vmax == g) & ~is_r & (d > 0)
    is_b = (d > 0) & ~is_r & ~is_g
    h = (np.select([is_r, is_g, is_b], [hr, hg, hb], default=0.0) * 60.0) % 360.0
    
    return h.astype(np.float32), l.astype(np.float32), s.astype(np.float32)

def hls2rgb_opencv(hls):
    h, l, s = hls[..., 0], hls[..., 1], hls[..., 2]
    hn = (h / 360.0) % 1.0
    m2 = np.where(l <= 0.5, l * (1.0 + s), l + s - l * s)
    m1 = 2.0 * l - m2
    def hue2rgb(t):
        t = t % 1.0
        return np.select([
            t < 1.0 / 6.0, t < 0.5, t < 2.0 / 3.0
        ], [
            m1 + (m2 - m1) * 6.0 * t, m2, m1 + (m2 - m1) * (2.0 / 3.0 - t) * 6.0
        ], default=m1)
    r = hue2rgb(hn + 1.0 / 3.0)
    g = hue2rgb(hn)
    b = hue2rgb(hn - 1.0 / 3.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)

@lru_cache(maxsize=201)
def _vibrance_lut(s_slider):
    """
    PhotoDemon's three-point saturation curve, sampled to a byte LUT.
    Reference: Forms/Adjustments_Color_Vibrance.frm and Classes/pdFilterLUT.cls in https://github.com/tannerhelland/PhotoDemon
    """
    adjustment = np.float32(65.0 * s_slider)
    mid_x = float(np.float32(127.0 - adjustment))
    mid_y = float(np.float32(127.0 + adjustment * 0.5))
    x = np.arange(256, dtype=np.float64)
    left_curve = x * mid_y / mid_x
    width = 255.0 - mid_x
    t = (x - mid_x) / width
    curvature = 3.0 * ((255.0 - mid_y) / width - 1.0) / mid_x
    right_curve = (
        t * 255.0 + (1.0 - t) * mid_y
        + width * width * (t * t * t - t) * curvature / 6.0
    )
    curve = np.where(x >= mid_x, right_curve, left_curve)
    lut = np.floor(np.clip(curve.astype(np.float32), 0, 255)).astype(np.uint8)
    lut.flags.writeable = False
    return lut

def apply_vibrance(s, s_slider):
    if s_slider == 0: return s
    lut = _vibrance_lut(float(s_slider))
    indices = np.floor(np.clip(s, 0, 1) * 255.0).astype(np.intp)
    return lut[indices].astype(np.float32) / 255.0

def to_uint8(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)

def function_hw1(input_image, mode, h_slider, s_slider, l_slider, brightness, contrast):
    if input_image is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)    
    
    # 请补充作业1的图像处理代码
    results = []
    img = input_image.astype(np.float32) / 255.0
    for use_opencv in (True, False):    
        if mode == "色相/饱和度":
            if use_opencv:
                hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
                h, l, s = cv2.split(hls)
            else: h, l, s = rgb2hls_opencv(img)
            h = (h + h_slider) % 360
            s = apply_vibrance(s, s_slider)
            l = np.clip(l + l_slider, 0, 1)
            hls = np.stack([h, l, s], axis=-1).astype(np.float32)
            if use_opencv: output_image = cv2.cvtColor(hls, cv2.COLOR_HLS2RGB)
            else: output_image = hls2rgb_opencv(hls)
        else:
            output_image = np.clip((img - 0.5) * (1 + contrast) + 0.5 + brightness, 0, 1)
        output_image = to_uint8(output_image)
        r, g, b = output_image[..., 0], output_image[..., 1], output_image[..., 2]
        output_float = output_image.astype(np.float32) / 255.0
        if use_opencv: h, l, s = cv2.split(cv2.cvtColor(output_float, cv2.COLOR_RGB2HLS))
        else: h, l, s = rgb2hls_opencv(output_float)
        hls_vision = np.stack([h, np.full_like(h, 0.5), np.ones_like(h)], axis=-1)
        if use_opencv: h_rgb = cv2.cvtColor(hls_vision, cv2.COLOR_HLS2RGB)
        else: h_rgb = hls2rgb_opencv(hls_vision)
        results.extend([output_image, r, g, b, to_uint8(h_rgb), to_uint8(s), to_uint8(l)])
        # h = np.rint(h.astype(np.float32) / 180 * 255).astype(np.uint8)

    return results



### HW2 参数设置 ###
checkpoint_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "checkpoint",
    "dcgan_checkpoint.pth",
)
nc = 3
nz = 100
ngf = 64
ngpu = 1
### HW2 参数设置 ###
device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
# device = torch.device("cpu")

class Generator(nn.Module):
    def __init__(self, ngpu):
        super(Generator, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is Z, going into a convolution. nz x 1 x 1
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # state size. (ngf*8) x 4 x 4
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # state size. (ngf*4) x 8 x 8
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # state size. (ngf*2) x 16 x 16
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # state size. (ngf) x 32 x 32
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # state size. (nc) x 64 x 64
        )

    def forward(self, input):
        return self.main(input)

@lru_cache(maxsize=1)
def get_dcgan():
    netG = Generator(ngpu).to(device)
    if (device.type == 'cuda') and (ngpu > 1):
        netG = nn.DataParallel(netG, list(range(ngpu)))
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    netG.load_state_dict(state)
    return netG.eval()

def generate_random_img(seed):
    netG = get_dcgan()
    rng = torch.Generator(device=device).manual_seed(int(seed))
    z = torch.randn(1, nz, 1, 1, generator=rng, device=device)
    with torch.inference_mode():
        image = netG(z)
    image = ((image[0] + 1) / 2).permute(1, 2, 0).cpu().numpy()
    return to_uint8(image)

def function_hw2(seed):
    if seed is None:
        raise gr.Error('输入错误：在处理之前请先输入一个随机数种子', duration=5)
    # 请补充作业2的图像处理代码
    img = generate_random_img(seed)
    return img

def generate_hw2_candidates(num_image):
    netG = get_dcgan()
    seeds, seen = [], set()
    # 要去重啊！！
    while len(seeds) < num_image:
        s = random.getrandbits(32)
        if s not in seen:
            seen.add(s)
            seeds.append(s)
    latents = []
    images = []
    for seed in seeds:
        rng = torch.Generator(device=device).manual_seed(seed)
        z = torch.randn(1, nz, 1, 1, generator=rng, device=device)
        latents.append(z)
        with torch.inference_mode():
            image = netG(z)
        image = ((image[0] + 1) / 2).permute(1, 2, 0).cpu().numpy()
        image = to_uint8(image)
        images.append(image)
    latents = torch.cat(latents, dim=0)
    return images, latents

def compute_hw2_edit_vector(latents, selected_indices):
    count = latents.shape[0]
    mask = torch.zeros(count, dtype=torch.bool)
    mask[list(selected_indices)] = True
    pos_mean = latents[mask].mean(dim=0, keepdim=True)
    neg_mean = latents[~mask].mean(dim=0, keepdim=True)
    edit_vector = pos_mean - neg_mean
    return edit_vector

def edit_hw2_image(seed, edit_vector):
    netG = get_dcgan()
    rng = torch.Generator(device=device).manual_seed(int(seed))
    z = torch.randn(1, nz, 1, 1, generator=rng, device=device)
    z += edit_vector
    with torch.inference_mode():
        image = netG(z)
    image = ((image[0] + 1) / 2).permute(1, 2, 0).cpu().numpy()
    return to_uint8(image)

@lru_cache(maxsize=2)
def get_cugan(scale):
    from realcugan_ncnn_py import Realcugan
    return Realcugan(gpuid=-1, scale=scale, noise=0)

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
    def forward(self, x):
        return x + self.layers(x)

class EDSR(nn.Module):
    def __init__(self, scale=2, num_blocks=8, channels=64):
        super().__init__()
        if scale not in (2, 3):
            raise ValueError("scale must be 2 or 3")
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(
            *(ResidualBlock(channels) for _ in range(num_blocks))
        )
        self.body_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.tail = nn.Sequential(
            nn.Conv2d(channels, channels * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.Conv2d(channels, 3, 3, padding=1)
        )
    def forward(self, x):
        # 输入为 [0, 1]
        features = self.head(x - 0.5)
        residual = self.body_conv(self.body(features))
        features = features + residual
        output = self.tail(features) + 0.5
        return output

class SRDataset(torch.utils.data.Dataset):
    def __init__(self, folder, scale, training):
        self.paths = sorted(
            p for p in Path(folder).rglob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        )
        if not self.paths:
            raise ValueError(f"No images found: {folder}")
        self.scale = scale
        self.training = training
        self.to_tensor = transforms.ToTensor()
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, index):
        # 每次随机切 [192, 192]
        with Image.open(self.paths[index]) as image:
            hr = image.convert("RGB")
        w, h = hr.size
        if self.training:
            if min(w, h) < 192:
                raise ValueError(f"Image smaller than 192 pixels: {self.paths[index]}")
            left = random.randint(0, w - 192)
            top = random.randint(0, h - 192)
            hr = hr.crop((left, top, left + 192, top + 192))
        else:
            hr = hr.crop((0, 0, w - w % self.scale, h - h % self.scale))
        lr = hr.resize(
            (hr.width // self.scale, hr.height // self.scale),
            Image.Resampling.BICUBIC,
        )
        return self.to_tensor(lr), self.to_tensor(hr)

@torch.inference_mode()
def evaluate_edsr(model, loader, run_device):
    model.eval()
    total_l1, total_psnr, count = 0.0, 0.0, 0
    # 测量 loss 和 psnr
    for lr, hr in loader:
        lr = lr.to(run_device)
        hr = hr.to(run_device)
        sr = model(lr)
        batch_size = hr.size(0)
        total_l1 += (nn.functional.l1_loss(sr, hr).item() * batch_size)
        mse = (sr.clamp(0, 1) - hr).square().flatten(1).mean(1)
        psnr = -10 * torch.log10(mse.clamp_min(1e-12))
        total_psnr += psnr.sum().item()
        count += batch_size
    return total_l1 / count, total_psnr / count

def train_edsr(train_dir, val_dir, scale=2, epochs=50, batch_size=8):
    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "scale": scale,
        "num_blocks": 16,
        "channels": 64,
    }
    model = EDSR(**config).to(run_device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.L1Loss()
    train_loader = torch.utils.data.DataLoader(
        SRDataset(train_dir, scale, training=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = torch.utils.data.DataLoader(
        SRDataset(val_dir, scale, training=False),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    save_dir = Path(__file__).resolve().parent / "checkpoint"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = float("-inf")
    history_path = save_dir / f"edsr_x{scale}_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch", "train_l1", "val_l1", "val_psnr_rgb"
        ])
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for lr, hr in train_loader:
                lr = lr.to(run_device)
                hr = hr.to(run_device)
                optimizer.zero_grad(set_to_none=True)
                sr = model(lr)
                loss = criterion(sr, hr)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * lr.size(0)
            train_loss = total_loss / len(train_loader.dataset)
            val_loss, val_psnr = evaluate_edsr(
                model, val_loader, run_device
            )
            writer.writerow([
                epoch, train_loss, val_loss, val_psnr
            ])
            file.flush()
            print(
                f"Epoch {epoch}: "
                f"train={train_loss:.5f}, "
                f"val={val_loss:.5f}, "
                f"PSNR={val_psnr:.2f} dB"
            )
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save(
                    {
                        "config": config,
                        "model": model.state_dict(),
                    },
                    save_dir / f"edsr_x{scale}_best.pth",
                )

@lru_cache(maxsize=2)
def get_edsr(scale):
    path = Path(__file__).resolve().parent / "checkpoint" / f"edsr_x{scale}_best.pth"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = EDSR(**state["config"])
    model.load_state_dict(state["model"])
    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(run_device).eval()

@torch.inference_mode()
def infer_edsr(img, scale=2):
    model = get_edsr(scale)
    run_device = next(model.parameters()).device
    image = Image.fromarray(img).convert("RGB")
    x = transforms.ToTensor()(image).unsqueeze(0).to(run_device)
    sr = model(x)[0].permute(1, 2, 0).cpu().numpy()
    return to_uint8(sr)

def function_hw3_cugan_2(img):
    if img is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    image = Image.fromarray(img).convert("RGB")
    output_cugan_2 = np.array(get_cugan(2).process_pil(image))
    return output_cugan_2

def function_hw3_edsr_2(img):
    if img is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    output_edsr_2 = infer_edsr(img, scale=2)
    return output_edsr_2

def function_hw3_cugan_3(img):
    if img is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    image = Image.fromarray(img).convert("RGB")
    output_cugan_3 = np.array(get_cugan(3).process_pil(image))
    return output_cugan_3

def function_hw3_edsr_3(img):
    if img is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    output_edsr_3 = infer_edsr(img, scale=3)
    return output_edsr_3

def function_hw3_noise(img):
    if img is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    # 高斯噪声
    gaussian = np.clip(
        img + np.random.normal(0, 25, img.shape), 0, 255
    ).astype(np.uint8)
    # 椒盐噪声
    salt_pepper = img.copy()
    mask = np.random.random(img.shape[:2])
    salt_pepper[mask < 0.025] = 0
    salt_pepper[mask > 0.975] = 255
    # JPEG 压缩
    with BytesIO() as buffer:
        Image.fromarray(img).save(buffer, format="JPEG", quality=30)
        buffer.seek(0)
        with Image.open(buffer) as image:
            jpeg = np.array(image.convert("RGB"))
            
    return [gaussian, salt_pepper, jpeg]


def add_hw4_gaussian_noise(image, var):
    if image is None:
        raise gr.Error("请先输入一张需要加噪的图像", duration=5)
    if var == 0:
        var = np.random.uniform(1, 2500)
    noise = np.random.normal(0, np.sqrt(var), image.shape)
    return np.rint(np.clip(image.astype(np.float32) + noise, 0, 255)).astype(np.uint8)

def add_hw4_salt_pepper_noise(image, p):
    if image is None:
        raise gr.Error("请先输入一张需要加噪的图像", duration=5)
    output = image.copy()
    mask = np.random.random(image.shape)
    output[mask < p / 2] = 0
    output[(mask >= p / 2) & (mask < p)] = 255
    return output

def add_hw4_uniform_noise(image, a):
    if image is None:
        raise gr.Error("请先输入一张需要加噪的图像", duration=5)
    noise = np.random.uniform(-a, a, image.shape)
    return np.rint(np.clip(image.astype(np.float32) + noise, 0, 255)).astype(np.uint8)

def compress_hw4_jpeg(image, quality=70):
    if image is None:
        raise gr.Error("请先输入一张需要加噪的图像", duration=5)
    with BytesIO() as buffer:
        Image.fromarray(image).convert("RGB").save(buffer, format="JPEG", quality=int(quality))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return np.array(compressed.convert("RGB"))

class DnCNN(nn.Module):
    def __init__(self, in_channels=3, depth=20, features=64):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers.extend([
                nn.Conv2d(features, features, 3, padding=1, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True),
            ])
        layers.append(nn.Conv2d(features, in_channels, 3, padding=1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        noise = self.layers(x)
        return x - noise

# -------------------------
# Normalization
# -------------------------

def rms_norm(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Normalize tensor to unit magnitude."""
    dim = list(range(1, x.ndim))
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=np.sqrt(norm.numel() / x.numel()))
    return x / norm.to(x.dtype)
def power_norm(x: torch.Tensor, dim: int = 1, alpha: float = 2.0, eps: float = 1e-4) -> torch.Tensor:
    """Power normalization.

    Args:
        x: Input tensor.
        dim: Dimension along which to normalize.
        alpha: Exponent to raise the absolute values before normalizing.
        eps: Small constant for numerical stability.
    Returns:
        Tensor where values along dim are non-negative and sum to 1.
    """
    x = torch.abs(x)
    x_alpha = x ** alpha
    return x_alpha / (x_alpha.sum(dim=dim, keepdim=True) + eps)
# -------------------------
# Global, Local Information Extraction
# -------------------------

def corrcoef_pt(x: torch.Tensor, rowvar: bool = True, clip: bool = False) -> torch.Tensor:
    """Compute Pearson correlation coefficients.

    Returns:
        Tensor containing correlation coefficients.
    """
    original_dtype = x.dtype
    x = x.to(torch.float32)
    if not rowvar:
        x = x.transpose(-1, -2)
    # Zero-mean and unit-variance (sample std) along feature axis
    mean = x.mean(dim=-1, keepdim=True)
    x = x - mean
    std = x.std(dim=-1, unbiased=True, keepdim=True) + 1e-4
    x_norm = x / std

    # Compute the correlation matrix as a dot product of the normalized tensor.
    corr = x_norm @ x_norm.transpose(-1, -2)

    # Optionally clip the values.
    if clip:
        corr = corr.clamp(-1, 1)

    return corr.to(original_dtype)

@torch.no_grad()
def compute_local_correlation(
    x: torch.Tensor,
    image_size: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Compute local correlation of patches.

    Args:
        x: Tensor of shape (B, C, K*K, H*W) representing unfolded patches.
        image_size: Optional (H, W). If None, assumes square with H=W=sqrt(HW).
    Returns:
        Tensor of shape (B, K*K, H, W) with correlation of each element to the
        center element in the KxK neighborhood.
    """
    B, C, KK, HW = x.shape

    # Determine image dimensions
    if image_size is None:
        H = W = int(HW ** 0.5)
    else:
        H, W = image_size

    # Rearrange to [B, HW, KK, C]
    x = x.permute(0, 3, 2, 1)

    # Compute correlation coefficients.
    coef = corrcoef_pt(x, clip=False)[:, :, KK // 2, :]
    # Reshape back to (B, KK, H, W)
    coef = coef.reshape(B, H, W, KK).permute(0, 3, 1, 2)

    return coef

class GlobalChannelAttention(nn.Module):
    """Channel attention using global statistics (mean, std).

    Args:
        in_dim: Number of conditioning features channels.
        out_dim: Number of feature channels to modulate.
    """
    def __init__(self, in_dim: int, out_dim: int):
        super(GlobalChannelAttention, self).__init__()
        self.conv = nn.Conv2d(in_dim * 2, in_dim * 2, 1, padding=0, bias=False)
        self.attention = nn.Sequential(
            nn.Conv2d(in_dim * 2, out_dim, 1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, 1, padding=0, bias=False),
            nn.Sigmoid(),
        )
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # cond statistics: (B, C, 1, 1)
        cond_mean = torch.mean(cond, dim=(2, 3), keepdim=True)
        cond_std = torch.std(cond, dim=(2, 3), keepdim=True)

        # (B, 2C, 1, 1)
        global_stat = torch.cat([cond_mean, cond_std], dim=1)

        global_stat = self.conv(global_stat)
        global_stat = rms_norm(global_stat)

        y = self.attention(global_stat)
        return x * y
def same_padding(kernel_size: int, dilation: int = 1) -> int:
    """Compute symmetric SAME padding for given kernel and dilation.

    Raises if symmetric padding is not integral.
    """
    eff = (kernel_size - 1) * dilation + 1
    pad_total = eff - 1
    if pad_total % 2 != 0:
        raise ValueError("No symmetric SAME padding for these parameters.")
    return pad_total // 2
# -------------------------
# Dynamic Image Denoising (DID) Block
# -------------------------

class DIDBlock(nn.Module):
    def __init__(
        self,
        kernel_size: int = 3,
        num_channels: int = 3,
        hidden_channels: int = 64,
        unfold_dilation: int = 2,
        power_alpha: float = 2.0,
    ):
        """Dynamic Image Denoising (DID) block.
        Args:
            kernel_size: Size of adaptive kernel (e.g., 3 for 3x3).
            num_channels: Number of input channels.
            hidden_channels: Intermediate feature channels.
            unfold_dilation: Dilation for unfolding patches when enabled.
            power_alpha: Exponent for power normalization of kernels.
        """
        super(DIDBlock, self).__init__()
        self.kernel_size = kernel_size
        self.unfold_dilation = unfold_dilation
        self.reflect_pad = nn.ReflectionPad2d(same_padding(kernel_size, dilation=unfold_dilation))
        self.power_alpha = power_alpha
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(num_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.kernel_predictor = nn.Conv2d(
            hidden_channels + self.kernel_size ** 2,  # features + local_corr
            kernel_size * kernel_size,
            kernel_size=3,
            padding=1,
            bias=False,
        )

        self.gca = GlobalChannelAttention(num_channels, hidden_channels)

        self.last_kernels: Optional[torch.Tensor] = None
        self.prev_kernels: Optional[torch.Tensor] = None
    def forward(
        self,
        inp: Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        use_dilation: bool = True,
        mix_alpha: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.
        Args:
            inp: Tuple (x, resi, prev_kernels).
            use_dilation: If True, unfold with dilation.
            mix_alpha: Optional mix-up factor at inference.
                       When training, a random mix_alpha in [0,1) is sampled per-batch.
        Returns:
            A tuple (out, residual, carried_kernels).
        """
        x_in, resi, prev_kernels = inp
        B, C, H, W = x_in.shape
        # Unfold patches
        padding, dilation = (0, self.unfold_dilation) if use_dilation else (1, 1)
        src = self.reflect_pad(x_in) if use_dilation else x_in
        patches = F.unfold(src, kernel_size=self.kernel_size, padding=padding, dilation=dilation)
        patches = patches.view(B, C, self.kernel_size * self.kernel_size, -1)

        # Local Correlation Module (LCM)
        local_corr = compute_local_correlation(patches, image_size=(H, W))
        # Feature Extraction Module (FEM)
        x_normed = rms_norm(x_in)
        features = self.feature_extractor(x_normed)

        # Global Statistics Module (GSM)
        if resi is not None:
            features = self.gca(features, cond=resi)

        # Kernel Prediction Module (KPM)
        features = torch.cat([features, local_corr], dim=1)
        features = rms_norm(features)
        # Predict kernel logits -> normalize to kernels that sum to 1
        kernel_logits = self.kernel_predictor(features)  # (B, k*k, H, W)
        kernels = kernel_logits.view(B, self.kernel_size * self.kernel_size, -1)  # (B, k*k, H*W)
        kernels = power_norm(kernels, dim=1, alpha=self.power_alpha, eps=1e-4)

        # Track kernels for adaptive stopping
        self.prev_kernels = prev_kernels
        self.last_kernels = kernels.clone()
        # Apply dynamic filtering
        kernels_weighted = kernels.unsqueeze(1)  # (B, 1, k*k, H*W)
        filtered = (patches * kernels_weighted).sum(dim=2).view(B, C, H, W)
        # Mixup augmentation
        if self.training:
            mix_alpha = torch.rand((B, 1, 1, 1), device=x_in.device)
            out = mix_alpha * x_in + (1.0 - mix_alpha) * filtered
        else:
            if mix_alpha is None:
                out = filtered
            else:
                out = mix_alpha * x_in + (1.0 - mix_alpha) * filtered
        if use_dilation:
            return out, x_in - out, self.prev_kernels
        else:
            return out, x_in - out, self.last_kernels.clone()

class IDFNet(nn.Module):
    """Iterative Dynamic Filtering (IDF) Network.

    Applies a DIDBlock repeatedly with optional adaptive early stopping.
    """
    def __init__(
        self,
        num_iter: int = 10,
        kernel_size: int = 3,
        num_channels: int = 3,
        hidden_channels: int = 64,
        halt_threshold: float = 0.015,
        **block_kwargs,
    ):
        """Args:
            num_iter: Number of iterations to apply the DIDBlock.
            kernel_size: Size of adaptive kernel.
            num_channels: Number of input channels.
            hidden_channels: Intermediate feature channels.
            halt_threshold: Threshold for adaptive early stopping.
        """
        super().__init__()
        self.num_iter = num_iter
        self.halt_threshold = halt_threshold
        self.block = DIDBlock(
            kernel_size,
            num_channels,
            hidden_channels,
            unfold_dilation=2,
            **block_kwargs,
        )
    def forward(
        self,
        x: torch.Tensor,
        adaptive_iter: bool = False,
        max_iter: Optional[int] = None,
        alpha_schedule: Optional[List[float]] = None,
    ) -> torch.Tensor:
        """Run iterative dynamic filtering.
        Args:
            x: Input tensor (B, C, H, W).
            adaptive_iter: Enable adaptive early stopping.
            max_iter: Maximum iterations (defaults to self.num_iter).
            alpha_schedule: Optional list of alpha values for mixup at
                            inference time per iteration.

        Returns:
            Output tensor (B, C, H, W).
        """
        output = (x, None, None)

        if max_iter is None:
            max_iter = self.num_iter
        for i in range(max_iter):
            mix_alpha = alpha_schedule[i] if alpha_schedule is not None else None
            output = self.block(output, use_dilation=(i % 2 == 0), mix_alpha=mix_alpha)
            if adaptive_iter and i % 2 == 1 and i > 1:
                loss = self._compute_adaptive_loss(self.block)
                if loss < self.halt_threshold:
                    break

        return output[0]
    def _compute_adaptive_loss(self, block: "DIDBlock") -> float:
        """
        Adaptive loss based on change in a average kernel value at the center.
        """
        kernels = block.last_kernels
        prev_kernels = block.prev_kernels
        avg_kernel = kernels.mean(dim=-1)
        prev_avg_kernel = prev_kernels.mean(dim=-1)
        center_idx = block.kernel_size * block.kernel_size // 2
        loss = F.l1_loss(avg_kernel[:, center_idx], prev_avg_kernel[:, center_idx])
        return loss.item()

def augment_img(img, mode=0):
    if mode == 0:
        return img
    elif mode == 1:
        return np.flipud(np.rot90(img))
    elif mode == 2:
        return np.flipud(img)
    elif mode == 3:
        return np.rot90(img, k=3)
    elif mode == 4:
        return np.flipud(np.rot90(img, k=2))
    elif mode == 5:
        return np.rot90(img)
    elif mode == 6:
        return np.rot90(img, k=2)
    elif mode == 7:
        return np.flipud(np.rot90(img, k=3))

def add_Gaussian_noise(img, noise_level1=2, noise_level2=25, generator=None, channel_wise=False):
    if generator is None:
        rng = np.random.default_rng()
    else:
        rng = generator
    C, H, W = img.shape
    if channel_wise:
        if noise_level1 == noise_level2:
            noise_level = noise_level1
        else:
            noise_level = rng.integers(noise_level1, noise_level2, size=3)
        n = np.concatenate([rng.normal(0.0, noise_level[i] / 255.0, (1, H, W)).astype(np.float32) for i, _ in enumerate(range(C))], axis=0)
    else:
        if noise_level1 == noise_level2:
            noise_level = noise_level1
        else:
            noise_level = rng.integers(noise_level1, noise_level2, size=1)

        n = rng.normal(0.0, noise_level / 255.0, (C, H, W)).astype(np.float32)
    result = np.clip(img + n, 0.0, 1.0)
    return result, noise_level

def _idf_image_paths(dataroot):
    paths = sorted(path.resolve() for path in Path(dataroot).iterdir()
                   if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    if not paths:
        raise ValueError(f"No images found in {dataroot}")
    return paths

def split_idf_data(dataroot, val_size=40, seed=0):
    paths = _idf_image_paths(dataroot)
    if not 0 < val_size < len(paths):
        raise ValueError("val_size must be between 1 and the number of images minus 1")
    random.Random(seed).shuffle(paths)
    return sorted(paths[val_size:]), sorted(paths[:val_size])

class IDFGaussianDataset(torch.utils.data.Dataset):
    def __init__(self, dataroot, patch_size=128, noise_level=15, seed=0, image_paths=None):
        self.GT_dir = list(image_paths) if image_paths is not None else _idf_image_paths(dataroot)
        if not self.GT_dir or patch_size < 3 or not np.isfinite(noise_level) or noise_level < 0:
            raise ValueError("Need images, patch_size >= 3 and finite noise_level >= 0")
        self.patch_size = patch_size
        self.noise_level = noise_level
        self.random = random.Random(seed)
        self.generator = np.random.default_rng(seed)
        for path in self.GT_dir:
            with Image.open(path) as image:
                if min(image.size) < patch_size:
                    raise ValueError(f"Image {path} is smaller than patch_size={patch_size}")

    def __getitem__(self, index):
        with Image.open(self.GT_dir[index]) as image:
            clean = np.array(image.convert("RGB"))
        h, w, _ = clean.shape
        rnd_h = self.random.randint(0, max(0, h - self.patch_size))
        rnd_w = self.random.randint(0, max(0, w - self.patch_size))
        clean_patch = clean[rnd_h:rnd_h + self.patch_size, rnd_w:rnd_w + self.patch_size, :]
        mode = self.random.randint(0, 7)
        clean_patch = augment_img(clean_patch, mode)
        clean_patch = clean_patch.transpose(2, 0, 1).astype(np.float32) / 255.
        noisy_patch, noise_level = add_Gaussian_noise(
            clean_patch, noise_level1=self.noise_level, noise_level2=self.noise_level,
            generator=self.generator, channel_wise=False)
        return {"GT": clean_patch, "LQ": noisy_patch,
                "file_name": Path(self.GT_dir[index]).name, "noise_level": noise_level}

    def __len__(self):
        return len(self.GT_dir)

class IDFDenoiser(nn.Module):
    def __init__(self, config=None, norm=None):
        super().__init__()
        self.config = dict(num_iter=10, kernel_size=3, num_channels=3,
                           hidden_channels=64, power_alpha=3.0, halt_threshold=0.015)
        self.config.update(config or {})
        self.norm = dict(mu_data=0.0, sigma_data=0.5,
                         raw_mean=[0.36187348, 0.4361255, 0.4335091],
                         raw_std=[0.19088039, 0.19967876, 0.21309015])
        self.norm.update(norm or {})
        self.model = IDFNet(**self.config)
        data_scale = np.float32(self.norm["sigma_data"]) / np.float32(self.norm["raw_std"])
        data_bias = np.float32(self.norm["mu_data"]) - np.float32(self.norm["raw_mean"]) * data_scale
        self.register_buffer("data_scale", torch.from_numpy(data_scale).reshape(1, -1, 1, 1))
        self.register_buffer("data_bias", torch.from_numpy(data_bias).reshape(1, -1, 1, 1))

    def normalize(self, x, reverse=False):
        if not reverse:
            x = x * self.data_scale.to(x)
            x = x + self.data_bias.to(x)
        else:
            x = x - self.data_bias.to(x)
            x = x / self.data_scale.to(x)
        return x

    def forward(self, noisy, adaptive_iter=False, max_iter=None, alpha_schedule=None):
        x = self.normalize(noisy)
        pred = self.model(x, adaptive_iter=adaptive_iter, max_iter=max_iter, alpha_schedule=alpha_schedule)
        pred = self.normalize(pred, reverse=True)
        return pred

def _ssim(img, img2):
    """Official IDF/BasicSR SSIM core; one channel, float64, range [0, 255]."""
    c1 = (0.01 * 255)**2
    c2 = (0.03 * 255)**2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]  # valid mode for window size 11
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()

def idf_metrics(img, img2):
    img, img2 = np.asarray(img, dtype=np.float64), np.asarray(img2, dtype=np.float64)
    if img.shape != img2.shape or img.ndim != 3 or img.shape[2] != 3 or min(img.shape[:2]) < 11:
        raise ValueError("Metrics require matching RGB images with height and width >= 11")
    mse = np.mean((img - img2) ** 2)
    psnr = 10. * np.log10(1. / (mse + 1e-8))
    ssim = np.mean([_ssim(img[..., i] * 255., img2[..., i] * 255.) for i in range(3)])
    return float(psnr), float(ssim)

def _idf_tensor(image, run_device):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(run_device)

@torch.no_grad()
def evaluate_idf(model, image_paths, noise_level=15, seed=0):
    was_training = model.training
    model.eval()
    run_device = next(model.parameters()).device
    totals = np.zeros(3, dtype=np.float64)
    if not image_paths:
        raise ValueError("Validation image list is empty")
    try:
        for index, path in enumerate(image_paths):
            with Image.open(path) as image:
                clean = np.array(image.convert("RGB"), dtype=np.float32) / 255.
            noisy, _ = add_Gaussian_noise(
                clean.transpose(2, 0, 1), noise_level, noise_level,
                generator=np.random.default_rng(np.random.SeedSequence([seed, index])))
            x = torch.from_numpy(noisy.copy()).unsqueeze(0).to(run_device)
            y = _idf_tensor(clean, run_device)
            pred = model.model(model.normalize(x))
            loss = F.l1_loss(pred, model.normalize(y)).item()
            restored = model.normalize(pred, reverse=True).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            psnr, ssim = idf_metrics(clean, restored)
            totals += (loss, psnr, ssim)
    finally:
        model.train(was_training)
    loss, psnr, ssim = totals / len(image_paths)
    return {"loss": float(loss), "psnr": float(psnr), "ssim": float(ssim)}

def _save_idf_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)

def _save_idf_history(save_dir, history, val_history):
    for filename, rows, fields in [
        ("idf_history.csv", history, ["step", "loss", "lr"]),
        ("idf_validation.csv", val_history, ["step", "loss", "psnr", "ssim"]),
    ]:
        with (save_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(10, 4))
    FigureCanvasAgg(figure)
    loss_axis, psnr_axis = figure.subplots(1, 2)
    loss_axis.plot([row["step"] for row in history], [row["loss"] for row in history],
                   label="Train L1", alpha=0.6, linewidth=0.6)
    if val_history:
        steps = [row["step"] for row in val_history]
        loss_axis.plot(steps, [row["loss"] for row in val_history], "o-", label="Validation L1")
        psnr_axis.plot(steps, [row["psnr"] for row in val_history], "o-")
    loss_axis.set(xlabel="Step", ylabel="L1 (normalized RGB)")
    loss_axis.legend()
    psnr_axis.set(xlabel="Step", ylabel="Validation PSNR (dB)")
    figure.tight_layout()
    figure.savefig(save_dir / "idf_loss.png", dpi=160)

def train_idf(train_dir=None, save_dir=None, steps=50000, batch_size=8,
              patch_size=128, noise_level=15, lr=1e-4, warmup=5000,
              val_size=40, val_every=1000, save_every=1000, log_every=100,
              seed=0, device=None, resume=None, model_config=None):
    import json
    root = Path(__file__).resolve().parent
    train_dir = Path(train_dir) if train_dir is not None else root / "data" / "CBSD432"
    save_dir = Path(save_dir) if save_dir is not None else root / "checkpoint" / "idf"
    if steps < 1 or min(val_every, save_every, log_every) < 1:
        raise ValueError("steps and validation/save/log intervals must be positive")
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    train_config = dict(batch_size=batch_size, patch_size=patch_size, noise_level=noise_level,
                        lr=lr, warmup=warmup, val_size=val_size, seed=seed)
    if state is not None:
        train_config = state["train_config"]
        if steps <= state["step"]:
            raise ValueError("steps must exceed the checkpoint's completed step")
        if model_config is not None and any(state["config"].get(k) != v for k, v in model_config.items()):
            raise ValueError("model_config differs from the checkpoint")
    elif (save_dir / "idf_last.pth").exists() or (save_dir / "idf_history.csv").exists():
        raise FileExistsError(f"Existing run in {save_dir}; use resume or a different save_dir")
    batch_size, patch_size, noise_level, lr, warmup, val_size, seed = (
        train_config[key] for key in ["batch_size", "patch_size", "noise_level", "lr", "warmup", "val_size", "seed"])
    if batch_size < 1 or not np.isfinite(lr) or lr <= 0 or warmup < 0 or seed < 0:
        raise ValueError("Need batch_size >= 1, lr > 0, warmup >= 0 and seed >= 0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if state is not None:
        split = state["split"]
        paths = [train_dir / name for name in split["train"]]
        val_paths = [train_dir / name for name in split["val"]]
        if any(not path.is_file() for path in paths + val_paths):
            raise FileNotFoundError("Checkpoint split does not match train_dir")
    else:
        paths, val_paths = split_idf_data(train_dir, val_size=val_size, seed=seed)
        split = {"seed": seed, "train": [path.name for path in paths], "val": [path.name for path in val_paths]}
    dataset = IDFGaussianDataset(train_dir, patch_size, noise_level, seed, image_paths=paths)
    if batch_size > len(dataset):
        raise ValueError("batch_size exceeds the number of training images")
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                         num_workers=0, drop_last=True,
                                         generator=torch.Generator().manual_seed(seed))
    model = IDFDenoiser(config=state["config"] if state else model_config,
                        norm=state["norm"] if state else None).to(run_device)
    optimizer = optim.AdamW(model.model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.999))
    history, val_history, best_psnr, step = [], [], float("-inf"), 0
    if state is not None:
        model.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, val_history = list(state["history"]), list(state["val_history"])
        best_psnr, step = state["best_psnr"], state["step"]
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "idf_split.json").write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"IDF: {len(paths)} train / {len(val_paths)} validation; device={run_device}; "
          f"Gaussian sigma={noise_level}; steps={step}->{steps}", flush=True)

    def checkpoint():
        return dict(config=model.config, norm=model.norm, model=model.model.state_dict(),
                    optimizer=optimizer.state_dict(), step=step, train_config=train_config,
                    split=split, history=history, val_history=val_history, best_psnr=best_psnr)

    iterator = iter(loader)
    model.train()
    try:
        while step < steps:
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            x = model.normalize(batch["LQ"].to(run_device))
            y = model.normalize(batch["GT"].to(run_device))
            learning_rate = lr * min(1.0, (step + 1) / warmup) if warmup else lr
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            loss = F.l1_loss(model.model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step + 1}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.model.parameters(), 0.1)
            optimizer.step()
            step += 1
            history.append({"step": step, "loss": loss.item(), "lr": learning_rate})
            if step % log_every == 0 or step == steps:
                recent = history[-log_every:]
                print(f"Step {step}/{steps}: train L1={np.mean([row['loss'] for row in recent]):.6f}, "
                      f"lr={learning_rate:.3g}", flush=True)
            if step % val_every == 0 or step == steps:
                metrics = evaluate_idf(model, val_paths, noise_level=noise_level, seed=seed)
                val_history.append({"step": step, **metrics})
                print(f"Validation: L1={metrics['loss']:.6f}, PSNR={metrics['psnr']:.3f} dB, "
                      f"SSIM={metrics['ssim']:.5f}", flush=True)
                if metrics["psnr"] > best_psnr:
                    best_psnr = metrics["psnr"]
                    _save_idf_checkpoint(checkpoint(), save_dir / "idf_best.pth")
            if step % save_every == 0 or step == steps:
                _save_idf_checkpoint(checkpoint(), save_dir / "idf_last.pth")
                _save_idf_history(save_dir, history, val_history)
    except KeyboardInterrupt:
        _save_idf_checkpoint(checkpoint(), save_dir / "idf_last.pth")
        _save_idf_history(save_dir, history, val_history)
        print(f"Interrupted at step {step}; saved idf_last.pth for resume", flush=True)
        raise
    final_path = save_dir / "idf_final.pth"
    _save_idf_checkpoint(checkpoint(), final_path)
    return final_path

def load_idf(checkpoint, device=None):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = IDFDenoiser(config=state["config"], norm=state["norm"])
    model.model.load_state_dict(state["model"])
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(run_device).eval()

IDF_TEST_CASES = {
    "gaussian_15": ("gaussian", 15),
    "gaussian_25": ("gaussian", 25),
    "gaussian_50": ("gaussian", 50),
    "salt_pepper_0.05": ("salt_pepper", 0.05),
    "uniform_25": ("uniform", 25),
    "uniform_50": ("uniform", 50),
    "jpeg_10_gaussian_15": ("jpeg", 10),
    "jpeg_30_gaussian_15": ("jpeg", 30),
    "jpeg_50_gaussian_15": ("jpeg", 50),
    "jpeg_70_gaussian_15": ("jpeg", 70),
    "jpeg_90_gaussian_15": ("jpeg", 90),
    "salt_pepper_0.012": ("salt_pepper", 0.012),
    "salt_pepper_0.016": ("salt_pepper", 0.016),
    "salt_pepper_0.02": ("salt_pepper", 0.02),
}

IDF_DEFAULT_TEST_CASES = tuple(IDF_TEST_CASES)

def degrade_idf(clean, case, generator):
    if case not in IDF_TEST_CASES:
        raise ValueError(f"Unknown test case: {case}; choices: {list(IDF_TEST_CASES)}")
    kind, value = IDF_TEST_CASES[case]
    noisy = np.array(clean, dtype=np.float32, copy=True)
    if kind == "salt_pepper":
        mask = generator.random(clean.shape)
        noisy[mask < value / 2] = 0
        noisy[(mask >= value / 2) & (mask < value)] = 1
    elif kind == "uniform":
        noisy = np.clip(noisy + generator.uniform(-value / 255., value / 255., clean.shape).astype(np.float32), 0, 1)
    else:
        if kind == "jpeg":
            with BytesIO() as buffer:
                Image.fromarray((noisy * 255.).round().clip(0, 255).astype(np.uint8)).save(buffer, "JPEG", quality=value)
                buffer.seek(0)
                with Image.open(buffer) as image:
                    noisy = np.array(image.convert("RGB"), dtype=np.float32) / 255.
            value = 15
        noisy, _ = add_Gaussian_noise(noisy.transpose(2, 0, 1), value, value, generator=generator)
        noisy = noisy.transpose(1, 2, 0)
    return np.ascontiguousarray(noisy)

@torch.no_grad()
def test_idf(checkpoint=None, test_dir=None, save_dir=None, cases=None,
             seed=0, device=None, save_images=False):
    import json
    root = Path(__file__).resolve().parent
    checkpoint = Path(checkpoint) if checkpoint is not None else root / "checkpoint" / "idf" / "idf_best.pth"
    test_dir = Path(test_dir) if test_dir is not None else root / "data" / "CBSD68"
    save_dir = Path(save_dir) if save_dir is not None else checkpoint.parent / "test_results"
    paths = _idf_image_paths(test_dir)
    cases = list(IDF_DEFAULT_TEST_CASES) if cases is None else list(cases)
    if not cases or any(case not in IDF_TEST_CASES for case in cases) or seed < 0:
        raise ValueError("Need at least one supported test case and seed >= 0")
    model = load_idf(checkpoint, device=device)
    run_device = next(model.parameters()).device
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "settings.json").write_text(json.dumps(
        {"checkpoint": str(checkpoint.resolve()), "test_dir": str(test_dir.resolve()),
         "seed": seed, "cases": cases,
         "salt_pepper_sampling": "independent RGB channels; p per channel",
         "metrics": "float RGB, PSNR epsilon=1e-8, SSIM window=11"}, indent=2), encoding="utf-8")
    summary = {}
    fields = ["case", "file", "input_psnr", "output_psnr", "input_ssim", "output_ssim"]
    with (save_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            case_index = list(IDF_TEST_CASES).index(case)
            rows = []
            for index, path in enumerate(paths):
                with Image.open(path) as image:
                    clean = np.array(image.convert("RGB"), dtype=np.float32) / 255.
                generator = np.random.default_rng(np.random.SeedSequence([seed, case_index, index]))
                noisy = degrade_idf(clean, case, generator)
                restored = model(_idf_tensor(noisy, run_device)).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                input_psnr, input_ssim = idf_metrics(clean, noisy)
                output_psnr, output_ssim = idf_metrics(clean, restored)
                row = dict(case=case, file=path.name, input_psnr=input_psnr,
                           output_psnr=output_psnr, input_ssim=input_ssim, output_ssim=output_ssim)
                writer.writerow(row)
                rows.append(row)
                if save_images:
                    image_dir = save_dir / "images" / case
                    image_dir.mkdir(parents=True, exist_ok=True)
                    comparison = np.concatenate([clean, noisy, restored], axis=1)
                    Image.fromarray((comparison * 255.).round().clip(0, 255).astype(np.uint8)).save(image_dir / f"{path.stem}.png")
            file.flush()
            summary[case] = {key: float(np.mean([row[key] for row in rows])) for key in fields[2:]}
            summary[case]["count"] = len(rows)
            print(f"{case}: {len(rows)} images, PSNR {summary[case]['input_psnr']:.3f} -> "
                  f"{summary[case]['output_psnr']:.3f} dB, SSIM {summary[case]['output_ssim']:.5f}", flush=True)
    with (save_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["case", "count", *fields[2:]])
        writer.writeheader()
        writer.writerows({"case": case, **metrics} for case, metrics in summary.items())
    return summary

@lru_cache(maxsize=1)
def get_idf():
    path = Path(__file__).resolve().parent / "checkpoint" / "idf" / "idf_best.pth"
    return load_idf(path)

@torch.inference_mode()
def function_hw4(input_image):
    if input_image is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    # 请补充作业4的图像处理代码
    image = Image.fromarray(input_image).convert("RGB")
    model = get_idf()
    run_device = next(model.parameters()).device
    x = transforms.ToTensor()(image).unsqueeze(0).to(run_device)
    output = model(x)[0].permute(1, 2, 0).cpu().numpy()
    return to_uint8(output)

class BasicAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        height, width = x.shape[-2:]
        x = F.pad(x, (0, -width % 8, 0, -height % 8), mode="replicate")
        return self.decoder(self.encoder(x))[:, :, :height, :width]


class LOLPairDataset(torch.utils.data.Dataset):
    def __init__(self, folder, patch_size=None):
        self.folder = Path(folder)
        self.names = sorted(path.name for path in (self.folder / "low").glob("*.png"))
        high_names = {path.name for path in (self.folder / "high").glob("*.png")}
        if not self.names or set(self.names) != high_names:
            raise ValueError(f"Need matching low/high PNG filenames in {self.folder}")
        if patch_size is not None and patch_size < 1:
            raise ValueError("patch_size must be positive")
        self.patch_size = patch_size
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(self.folder / "low" / name) as image:
            low = image.convert("RGB")
        with Image.open(self.folder / "high" / name) as image:
            high = image.convert("RGB")
        if low.size != high.size:
            raise ValueError(f"Low/high sizes differ: {name}")
        if self.patch_size is not None:
            size = self.patch_size
            width, height = low.size
            if min(width, height) < size:
                raise ValueError(f"Image smaller than patch_size={size}: {name}")
            left, top = random.randint(0, width - size), random.randint(0, height - size)
            box = (left, top, left + size, top + size)
            low, high = low.crop(box), high.crop(box)
        return self.to_tensor(low), self.to_tensor(high)

def train_basic_ae(train_dir=None, save_dir=None, epochs=50, batch_size=8,
                   lr=1e-3, patch_size=128, device=None, seed=0):
    root = Path(__file__).resolve().parent
    train_dir = Path(train_dir) if train_dir is not None else root / "data" / "our485"
    save_dir = Path(save_dir) if save_dir is not None else root / "checkpoint" / "basic_ae"
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, batch_size and lr must be positive")
    random.seed(seed)
    torch.manual_seed(seed)
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = torch.utils.data.DataLoader(
        LOLPairDataset(train_dir, patch_size), batch_size=batch_size,
        shuffle=True, num_workers=0,
    )
    model = BasicAE().to(run_device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()
    save_dir.mkdir(parents=True, exist_ok=True)
    config = dict(epochs=epochs, batch_size=batch_size, lr=lr,
                  patch_size=patch_size, seed=seed, train_dir=str(train_dir))
    history = []
    print(f"BasicAE: {len(loader.dataset)} training pairs; device={run_device}", flush=True)
    with (save_dir / "basic_ae_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_l1"])
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for low, high in loader:
                low, high = low.to(run_device), high.to(run_device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(low)
                loss = criterion(prediction, high)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * low.size(0)
            epoch_loss = total_loss / len(loader.dataset)
            history.append(epoch_loss)
            writer.writerow([epoch, epoch_loss])
            file.flush()
            torch.save({"model": model.state_dict(), "epoch": epoch, "train_config": config},
                       save_dir / "basic_ae.pth")
            print(f"Epoch {epoch}/{epochs}: train L1={epoch_loss:.6f}", flush=True)
    figure, axis = plt.subplots()
    axis.plot(range(1, epochs + 1), history)
    axis.set(xlabel="Epoch", ylabel="Training L1")
    figure.tight_layout()
    figure.savefig(save_dir / "basic_ae_loss.png", dpi=150)
    plt.close(figure)
    return model

@torch.inference_mode()
def test_basic_ae(checkpoint=None, test_dir=None, save_dir=None, device=None):
    root = Path(__file__).resolve().parent
    checkpoint = Path(checkpoint) if checkpoint is not None else root / "checkpoint" / "basic_ae" / "basic_ae.pth"
    test_dir = Path(test_dir) if test_dir is not None else root / "data" / "eval15"
    save_dir = Path(save_dir) if save_dir is not None else checkpoint.parent / "test_results"
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = BasicAE().to(run_device)
    model.load_state_dict(state["model"])
    model.eval()
    dataset = LOLPairDataset(test_dir)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    save_dir.mkdir(parents=True, exist_ok=True)
    total_l1, total_psnr = 0.0, 0.0
    with (save_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "l1", "psnr_rgb"])
        for name, (low, high) in zip(dataset.names, loader):
            high = high.to(run_device)
            prediction = model(low.to(run_device))
            l1 = F.l1_loss(prediction, high).item()
            mse = F.mse_loss(prediction, high).item()
            psnr = float(-10 * np.log10(max(mse, 1e-12)))
            total_l1 += l1
            total_psnr += psnr
            writer.writerow([name, l1, psnr])
            image = prediction[0].permute(1, 2, 0).cpu().numpy()
            Image.fromarray(to_uint8(image)).save(save_dir / name)
    metrics = {"l1": total_l1 / len(dataset), "psnr_rgb": total_psnr / len(dataset)}
    print(f"BasicAE test: {len(dataset)} images; L1={metrics['l1']:.6f}, "
          f"PSNR={metrics['psnr_rgb']:.2f} dB", flush=True)
    return metrics

class ZeroDCE(nn.Module):
    def __init__(self):
        super().__init__()
        self.e_conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.e_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.e_conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.e_conv4 = nn.Conv2d(32, 32, 3, padding=1)
        self.e_conv5 = nn.Conv2d(64, 32, 3, padding=1)
        self.e_conv6 = nn.Conv2d(64, 32, 3, padding=1)
        self.e_conv7 = nn.Conv2d(64, 24, 3, padding=1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                nn.init.zeros_(layer.bias)

    @staticmethod
    def apply_curves(image, curves):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Expected RGB input with shape N x 3 x H x W")
        if curves.shape != (image.shape[0], 24, *image.shape[-2:]):
            raise ValueError("Eight RGB curves require N x 24 x H x W maps")
        enhanced = image
        for curve in curves.chunk(8, dim=1):
            enhanced = enhanced + curve * (enhanced.square() - enhanced)
        return enhanced

    def forward(self, x):
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        curves = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))
        return self.apply_curves(x, curves), curves

class ZeroDCELoss(nn.Module):
    def __init__(self, exposure=0.6, weights=None):
        super().__init__()
        if not np.isfinite(exposure) or not 0 <= exposure <= 1:
            raise ValueError("exposure must be in [0, 1]")
        self.exposure = float(exposure)
        self.weights = dict(spatial=1.0, exposure=10.0, color=5.0, tv=200.0)
        if weights is not None:
            for key, value in weights.items():
                if key not in self.weights or not np.isfinite(value) or value < 0:
                    raise ValueError("Loss weights must be known, finite and nonnegative")
                self.weights[key] = float(value)
        kernels = torch.tensor([
            [[0., 0., 0.], [-1., 1., 0.], [0., 0., 0.]],
            [[0., 0., 0.], [0., 1., -1.], [0., 0., 0.]],
            [[0., -1., 0.], [0., 1., 0.], [0., 0., 0.]],
            [[0., 0., 0.], [0., 1., 0.], [0., -1., 0.]],
        ]).unsqueeze(1)
        self.register_buffer("spatial_kernels", kernels)

    def spatial_consistency(self, low, enhanced):
        low_gray = F.avg_pool2d(low.mean(dim=1, keepdim=True), 4)
        enhanced_gray = F.avg_pool2d(enhanced.mean(dim=1, keepdim=True), 4)
        kernels = self.spatial_kernels.to(low_gray)
        low_gradient = F.conv2d(low_gray, kernels, padding=1)
        enhanced_gradient = F.conv2d(enhanced_gray, kernels, padding=1)
        return (low_gradient - enhanced_gradient).square().sum(dim=1).mean()

    def exposure_control(self, enhanced):
        local_mean = F.avg_pool2d(enhanced.mean(dim=1, keepdim=True), 16)
        return (local_mean - self.exposure).square().mean()

    def color_constancy(self, enhanced):
        red, green, blue = enhanced.mean(dim=(2, 3)).unbind(dim=1)
        differences = torch.stack([red - green, red - blue, blue - green], dim=1)
        return torch.linalg.vector_norm(differences.square(), dim=1).mean()

    def illumination_smoothness(self, curves):
        zero = curves.sum() * 0.0
        vertical = (curves[:, :, 1:, :] - curves[:, :, :-1, :]).square().mean() if curves.shape[2] > 1 else zero
        horizontal = (curves[:, :, :, 1:] - curves[:, :, :, :-1]).square().mean() if curves.shape[3] > 1 else zero
        return 2 * curves.shape[1] * (vertical + horizontal)

    def forward(self, low, enhanced, curves):
        if low.ndim != 4 or low.shape[1] != 3 or enhanced.shape != low.shape:
            raise ValueError("Loss inputs must be matching N x 3 x H x W RGB tensors")
        if min(low.shape[-2:]) < 16:
            raise ValueError("Zero-DCE losses require height and width >= 16")
        if curves.shape != (low.shape[0], 24, *low.shape[-2:]):
            raise ValueError("Curve maps must have shape N x 24 x H x W")
        losses = dict(spatial=self.spatial_consistency(low, enhanced),
                      exposure=self.exposure_control(enhanced),
                      color=self.color_constancy(enhanced),
                      tv=self.illumination_smoothness(curves))
        total = sum(self.weights[key] * value for key, value in losses.items())
        return dict(total=total, **losses)


class LowLightDataset(torch.utils.data.Dataset):
    def __init__(self, folder, image_size=256):
        self.paths = sorted(Path(folder).glob("*.png"))
        if not self.paths:
            raise ValueError(f"No low-light PNG images found: {folder}")
        if image_size < 16:
            raise ValueError("image_size must be >= 16 for the exposure loss")
        self.image_size = image_size
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            low = image.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.LANCZOS)
        return self.to_tensor(low)


def train_zero_dce(train_dir=None, save_dir=None, epochs=200, batch_size=8,
                   lr=1e-4, image_size=256, device=None, seed=0,
                   exposure=0.6, loss_weights=None):
    """Train on our485/low only; adapt the official workflow to LOL PNGs."""
    root = Path(__file__).resolve().parent
    train_dir = Path(train_dir) if train_dir is not None else root / "data" / "our485"
    save_dir = Path(save_dir) if save_dir is not None else root / "checkpoint" / "zero_dce"
    if epochs < 1 or batch_size < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Need positive epochs, batch_size and finite lr")
    random.seed(seed)
    torch.manual_seed(seed)
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = torch.utils.data.DataLoader(
        LowLightDataset(train_dir / "low", image_size), batch_size=batch_size,
        shuffle=True, num_workers=0,
    )
    model = ZeroDCE().to(run_device)
    criterion = ZeroDCELoss(exposure, loss_weights).to(run_device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    config = dict(epochs=epochs, batch_size=batch_size, lr=lr, image_size=image_size,
                  seed=seed, exposure=exposure, loss_weights=criterion.weights,
                  weight_decay=1e-4, grad_clip_norm=0.1, train_dir=str(train_dir))
    save_dir.mkdir(parents=True, exist_ok=True)
    fields = ["total", "spatial", "exposure", "color", "tv"]
    history = []
    print(f"Zero-DCE: {len(loader.dataset)} low-light images; device={run_device}", flush=True)
    with (save_dir / "zero_dce_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", *fields])
        for epoch in range(1, epochs + 1):
            model.train()
            totals = np.zeros(len(fields), dtype=np.float64)
            for low in loader:
                low = low.to(run_device)
                optimizer.zero_grad(set_to_none=True)
                enhanced, curves = model(low)
                losses = criterion(low, enhanced, curves)
                losses["total"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                optimizer.step()
                totals += np.array([losses[key].item() for key in fields]) * low.size(0)
            averages = totals / len(loader.dataset)
            history.append(averages)
            writer.writerow([epoch, *averages.tolist()])
            file.flush()
            torch.save({"model": model.state_dict(), "epoch": epoch, "train_config": config},
                       save_dir / "zero_dce.pth")
            print(f"Epoch {epoch}/{epochs}: total={averages[0]:.6f}, "
                  f"spatial={averages[1]:.6f}, exposure={averages[2]:.6f}, "
                  f"color={averages[3]:.6f}, tv={averages[4]:.6f}", flush=True)
    values = np.array(history)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(range(1, epochs + 1), values[:, 0])
    axes[0].set(xlabel="Epoch", ylabel="Weighted total loss")
    for index, key in enumerate(fields[1:], 1):
        axes[1].plot(range(1, epochs + 1), values[:, index], label=key)
    axes[1].set(xlabel="Epoch", ylabel="Unweighted component loss")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(save_dir / "zero_dce_loss.png", dpi=150)
    plt.close(figure)
    return model


@torch.inference_mode()
def test_zero_dce(checkpoint=None, test_dir=None, save_dir=None, device=None):
    """Evaluate full-resolution eval15 pairs with the same RGB metrics as BasicAE."""
    root = Path(__file__).resolve().parent
    checkpoint = Path(checkpoint) if checkpoint is not None else root / "checkpoint" / "zero_dce" / "zero_dce.pth"
    test_dir = Path(test_dir) if test_dir is not None else root / "data" / "eval15"
    save_dir = Path(save_dir) if save_dir is not None else checkpoint.parent / "test_results"
    run_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ZeroDCE().to(run_device)
    model.load_state_dict(state["model"])
    model.eval()
    dataset = LOLPairDataset(test_dir)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    save_dir.mkdir(parents=True, exist_ok=True)
    total_l1, total_psnr = 0.0, 0.0
    with (save_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "l1", "psnr_rgb"])
        for name, (low, high) in zip(dataset.names, loader):
            high = high.to(run_device)
            enhanced, _ = model(low.to(run_device))
            l1 = F.l1_loss(enhanced, high).item()
            mse = F.mse_loss(enhanced, high).item()
            psnr = float(-10 * np.log10(max(mse, 1e-12)))
            total_l1 += l1
            total_psnr += psnr
            writer.writerow([name, l1, psnr])
            image = enhanced[0].permute(1, 2, 0).cpu().numpy()
            Image.fromarray(to_uint8(image)).save(save_dir / name)
    metrics = dict(l1=total_l1 / len(dataset), psnr_rgb=total_psnr / len(dataset))
    print(f"Zero-DCE test: {len(dataset)} images; L1={metrics['l1']:.6f}, "
          f"PSNR={metrics['psnr_rgb']:.2f} dB", flush=True)
    return metrics

@lru_cache(maxsize=1)
def get_hw5_models():
    root = Path(__file__).resolve().parent / "checkpoint"
    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for name, model in [("basic_ae", BasicAE()), ("zero_dce", ZeroDCE())]:
        path = root / name / f"{name}.pth"
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        models.append(model.to(run_device).eval())
    return tuple(models)


@torch.inference_mode()
def function_hw5(input_image):
    if input_image is None:
        raise gr.Error('输入错误：在处理之前请先输入一张图像', duration=5)
    image = Image.fromarray(input_image).convert("RGB")
    basic_model, zero_model = get_hw5_models()
    run_device = next(basic_model.parameters()).device
    x = transforms.ToTensor()(image).unsqueeze(0).to(run_device)
    basic_output = basic_model(x)[0].permute(1, 2, 0).cpu().numpy()
    zero_output, _ = zero_model(x)
    zero_output = zero_output[0].permute(1, 2, 0).cpu().numpy()
    return to_uint8(basic_output), to_uint8(zero_output)

# if __name__ == "__main__":
#     train_zero_dce(epochs=200)
#     metrics = test_zero_dce()