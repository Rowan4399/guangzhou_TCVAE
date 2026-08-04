"""Visualize Guangzhou TCVAE original and reconstructed trajectories.

Run from this directory:
    E:\\Users\\93176\\anaconda3\\envs\\tcvae\\python.exe visualize_tcvae_reconstruction.py

The script loads the saved checkpoint, reconstructs selected trajectories with
the posterior mean, and saves a blue (original) / yellow (reconstruction)
comparison figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.nn.utils import weight_norm


# These values must match the settings used for the saved checkpoint.
CIN, T, M = 4, 200, 64
K = 1000
HDIMS = [64, 64, 64]
KSIZE, DBASE, DROPOUT, SF = 16, 2, 0.2, 10
AIRPORT_LAT, AIRPORT_LON = 23.389627, 113.307648


class CausalConv1d(nn.Module):
    def __init__(self, ci: int, co: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = (kernel - 1) * dilation
        self.conv = weight_norm(nn.Conv1d(ci, co, kernel, dilation=dilation))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class ResBlock(nn.Module):
    def __init__(self, ci: int, co: int, kernel: int, dilation: int, dropout: float, is_last: bool = False) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(ci, co, kernel, dilation)
        self.conv2 = CausalConv1d(co, co, kernel, dilation)
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Conv1d(ci, co, 1) if ci != co else None
        self.is_last = is_last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dropout(F.relu(self.conv1(x)))
        y = self.conv2(y)
        y = self.dropout(F.relu(y)) if not self.is_last else self.dropout(y)
        return y + (x if self.down is None else self.down(x))


class TCN(nn.Module):
    def __init__(self, ci: int, hidden_dims: list[int], kernel: int, dilation_base: int, dropout: float) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        for i, channels in enumerate(hidden_dims):
            blocks.append(ResBlock(ci, channels, kernel, dilation_base**i, dropout, i == len(hidden_dims) - 1))
            ci = channels
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tcn = TCN(CIN, HDIMS, KSIZE, DBASE, DROPOUT)
        self.pool = nn.AvgPool1d(SF)
        hdim = HDIMS[-1] * (T // SF)
        self.fc_mu = nn.Linear(hdim, M)
        self.fc_lv = nn.Linear(hdim, M)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.pool(self.tcn(x)).flatten(1)
        return self.fc_mu(h), F.hardtanh(self.fc_lv(h), -6.0, 2.0)


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.initial_length = T // SF
        self.initial_channels = HDIMS[0]
        self.fc = nn.Linear(M, self.initial_channels * self.initial_length)
        self.up = nn.Upsample(scale_factor=SF)
        self.tcn = TCN(self.initial_channels, HDIMS, KSIZE, DBASE, DROPOUT)
        self.head = nn.Conv1d(HDIMS[-1], CIN, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, self.initial_channels, self.initial_length)
        return self.head(self.tcn(self.up(h)))


class VampLSR(nn.Module):
    def __init__(self, encoder: Encoder, k: int) -> None:
        super().__init__()
        self.enc = encoder
        self.K = k
        self.register_buffer("idle", torch.eye(k))
        self.pseudoNN = nn.Sequential(
            nn.Linear(k, k), nn.ReLU(), nn.Linear(k, CIN * T), nn.Hardtanh(-1.0, 1.0)
        )
        self.prior_w = nn.Parameter(torch.zeros(k))


class TCVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = Encoder()
        self.dec = Decoder()
        self.lsr = VampLSR(self.enc, K)
        self.log_scale = nn.Parameter(torch.zeros(1))


def resolve_project_root() -> Path:
    """Support execution from either the project folder or a parent folder."""
    script_root = Path(__file__).resolve().parent
    if (script_root / "data" / "guangzhou_tcvae_landing_X.npz").exists():
        return script_root
    raise FileNotFoundError("未找到 data/guangzhou_tcvae_landing_X.npz。")


def reconstruct_mean(
    model: TCVAE, normalized_x: np.ndarray, device: torch.device, batch_size: int = 1000
) -> np.ndarray:
    """Decode posterior means in batches to keep GPU/CPU memory bounded."""
    with torch.no_grad():
        chunks = []
        for start in range(0, len(normalized_x), batch_size):
            tensor = torch.from_numpy(normalized_x[start : start + batch_size]).to(device)
            mu, _ = model.enc(tensor)
            chunks.append(model.dec(mu).cpu().numpy())
        return np.concatenate(chunks, axis=0)


def deadreckon_to_airport(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert track, groundspeed and time to lat/lon, with the final point at CAN."""
    track_deg, gs_kts, tsec = features[:, 0], features[:, 1], features[:, 3]
    dt = np.diff(tsec, axis=1, prepend=tsec[:, :1])
    distance = gs_kts * 0.514444 * dt
    heading = np.radians(track_deg)
    east = np.cumsum(distance * np.sin(heading), axis=1)
    north = np.cumsum(distance * np.cos(heading), axis=1)
    lat = north / 111320.0
    lon = east / (111320.0 * np.cos(np.radians(AIRPORT_LAT)))
    return lat + AIRPORT_LAT - lat[:, -1:], lon + AIRPORT_LON - lon[:, -1:]


def postprocess_reconstruction(features: np.ndarray, source_x: np.ndarray) -> np.ndarray:
    """Apply the notebook's physical constraints before map reconstruction."""
    result = features.astype(np.float32, copy=True)
    result[:, 0] = np.mod(result[:, 0], 360.0)
    result[:, 1] = np.clip(result[:, 1], source_x[:, 1].min(), source_x[:, 1].max())
    result[:, 2] = np.clip(result[:, 2], source_x[:, 2].min(), source_x[:, 2].max())
    elapsed = result[:, 3] - result[:, 3, :1]
    elapsed[:, 0] = 0.0
    result[:, 3] = np.maximum.accumulate(elapsed, axis=1)
    return result


def get_font(size: int) -> ImageFont.FreeTypeFont:
    """Use a Windows CJK font so all labels and legends are rendered in Chinese."""
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    if not font_path.exists():
        raise FileNotFoundError("未找到中文字体 C:\\Windows\\Fonts\\msyh.ttc。")
    return ImageFont.truetype(font_path, size=size)


def draw_trajectory_panel(
    canvas: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    lon: np.ndarray,
    lat: np.ndarray,
    color: str,
    title: str,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    font: ImageFont.FreeTypeFont,
    small_font: ImageFont.FreeTypeFont,
) -> None:
    """Draw one non-overlaid trajectory panel using Pillow, not Matplotlib."""
    left, top, right, bottom = rect
    canvas.rectangle(rect, outline="#5a5a5a", width=2)
    canvas.text((left, top - 45), title, fill="#111111", font=font)
    x0, x1 = x_limits
    y0, y1 = y_limits

    def project(xs: np.ndarray, ys: np.ndarray) -> list[tuple[int, int]]:
        px = left + (xs - x0) / (x1 - x0) * (right - left)
        py = bottom - (ys - y0) / (y1 - y0) * (bottom - top)
        return list(zip(px.astype(int), py.astype(int)))

    # Light coordinate grid and labels.
    for value in np.linspace(x0, x1, 5):
        px = int(left + (value - x0) / (x1 - x0) * (right - left))
        canvas.line((px, top, px, bottom), fill="#e5e5e5", width=1)
        canvas.text((px - 25, bottom + 8), f"{value:.3f}", fill="#444444", font=small_font)
    for value in np.linspace(y0, y1, 5):
        py = int(bottom - (value - y0) / (y1 - y0) * (bottom - top))
        canvas.line((left, py, right, py), fill="#e5e5e5", width=1)
        canvas.text((left - 67, py - 9), f"{value:.3f}", fill="#444444", font=small_font)

    for index in range(len(lon)):
        canvas.line(project(lon[index], lat[index]), fill=color, width=3)

    airport_x, airport_y = project(np.asarray([AIRPORT_LON]), np.asarray([AIRPORT_LAT]))[0]
    canvas.polygon([(airport_x, airport_y - 10), (airport_x - 9, airport_y + 8), (airport_x + 9, airport_y + 8)], fill="#111111")
    legend_top = top + 16
    canvas.line((left + 18, legend_top + 12, left + 58, legend_top + 12), fill=color, width=4)
    canvas.text((left + 66, legend_top), "原始轨迹" if title == "原始轨迹" else "重构轨迹", fill="#111111", font=small_font)
    canvas.polygon([(left + 28, legend_top + 36), (left + 22, legend_top + 48), (left + 34, legend_top + 48)], fill="#111111")
    canvas.text((left + 66, legend_top + 31), "广州白云机场", fill="#111111", font=small_font)
    canvas.text((left + (right - left) // 2 - 24, bottom + 42), "经度", fill="#222222", font=font)
    canvas.text((left - 90, top - 28), "纬度", fill="#222222", font=font)


def save_comparison_image(
    output_path: Path,
    lon_original: np.ndarray,
    lat_original: np.ndarray,
    lon_reconstructed: np.ndarray,
    lat_reconstructed: np.ndarray,
) -> None:
    """Save two side-by-side panels without overlaying original/reconstructed paths."""
    width, height = 2400, 1320
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = get_font(38), get_font(27), get_font(20)
    draw.text((70, 30), "广州 TCVAE：原始轨迹与重构轨迹对比（不叠加）", fill="#111111", font=title_font)

    all_lon = np.concatenate([lon_original.ravel(), lon_reconstructed.ravel()])
    all_lat = np.concatenate([lat_original.ravel(), lat_reconstructed.ravel()])
    lon_pad = max((all_lon.max() - all_lon.min()) * 0.04, 1e-4)
    lat_pad = max((all_lat.max() - all_lat.min()) * 0.04, 1e-4)
    x_limits = (float(all_lon.min() - lon_pad), float(all_lon.max() + lon_pad))
    y_limits = (float(all_lat.min() - lat_pad), float(all_lat.max() + lat_pad))
    draw_trajectory_panel(
        draw, (145, 145, 1110, 1160), lon_original, lat_original, "#1f77b4", "原始轨迹",
        x_limits, y_limits, label_font, small_font,
    )
    draw_trajectory_panel(
        draw, (1325, 145, 2290, 1160), lon_reconstructed, lat_reconstructed, "#f2c300", "重构轨迹",
        x_limits, y_limits, label_font, small_font,
    )
    image.save(output_path, format="PNG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用广州 TCVAE 保存原始轨迹与重构轨迹的对比图。")
    parser.add_argument("--num-trajectories", type=int, default=6, help="要展示的轨迹数量（默认：6）。")
    parser.add_argument("--seed", type=int, default=0, help="随机抽样种子（默认：0）。")
    parser.add_argument("--indices", type=int, nargs="+", help="指定数据集中的轨迹索引；提供后忽略随机抽样。")
    parser.add_argument("--output", type=Path, help="输出 PNG 路径（默认：results/原始与重构轨迹对比.png）。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_trajectories < 1:
        raise ValueError("--num-trajectories 必须大于 0。")

    root = resolve_project_root()
    output_path = args.output or root / "results" / "原始与重构轨迹对比.png"
    if not output_path.is_absolute():
        output_path = root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(root / "data" / "guangzhou_tcvae_landing_X.npz", allow_pickle=True)
    x = data["X"].astype(np.float32)
    xmin, xmax = x.min(axis=0, keepdims=True), x.max(axis=0, keepdims=True)
    value_range = np.maximum(xmax - xmin, 1e-8)
    normalized_x = (2.0 * (x - xmin) / value_range - 1.0).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TCVAE().to(device)
    checkpoint = root / "results" / "tcvae_guangzhou.pt"
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    if args.indices:
        indices = np.asarray(args.indices, dtype=int)
    else:
        indices = np.random.default_rng(args.seed).choice(len(x), min(args.num_trajectories, len(x)), replace=False)
    if np.any(indices < 0) or np.any(indices >= len(x)):
        raise IndexError(f"轨迹索引必须在 [0, {len(x) - 1}] 范围内。")

    # Only decode the selected trajectories.  This makes the visualization quick
    # to run and avoids consuming memory to reconstruct data that is not plotted.
    original = x[indices]
    reconstruction_n = reconstruct_mean(model, normalized_x[indices], device)
    reconstruction = (reconstruction_n + 1.0) / 2.0 * value_range + xmin
    reconstruction = postprocess_reconstruction(reconstruction, x)
    lat_original, lon_original = deadreckon_to_airport(original)
    lat_reconstructed, lon_reconstructed = deadreckon_to_airport(reconstruction)

    save_comparison_image(
        output_path, lon_original, lat_original, lon_reconstructed, lat_reconstructed
    )
    print(f"设备: {device}")
    print(f"已保存 {len(indices)} 条轨迹的对比图: {output_path}")
    print("轨迹索引:", ", ".join(map(str, indices)))


if __name__ == "__main__":
    main()
