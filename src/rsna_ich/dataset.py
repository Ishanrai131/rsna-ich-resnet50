"""PyTorch Dataset and DataLoader for windowed CT slices."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .dicom_io import DEFAULT_WINDOWS, Window, read_windowed_image
from .labels import LABELS, NUM_LABELS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_path(path: Union[str, Path], image_root: Optional[Union[str, Path]]) -> Path:
    """Resolve a manifest ``path`` against ``image_root``."""
    path = Path(path)
    if path.is_absolute() or image_root is None:
        return path
    return Path(image_root) / path


class ICHSliceDataset(Dataset):
    """Each item is ``(image, target)``: a 3-channel float tensor and 6 labels.

    ``image`` is ``float32`` with shape ``[3, image_size, image_size]``.
    ``target`` is ``float32`` with shape ``[6]`` in :data:`rsna_ich.labels.LABELS`
    order.  If the DataFrame has no label columns, targets are zeros, which
    lets the same dataset be used for prediction.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_root: Optional[Union[str, Path]],
        windows: Sequence[Window] = DEFAULT_WINDOWS,
        image_size: int = 256,
        train: bool = False,
        imagenet_norm: bool = True,
        hflip: bool = True,
        affine_degrees: float = 0.0,
        affine_translate: float = 0.0,
        affine_scale: float = 0.0,
        noise_std: float = 0.0,
    ) -> None:
        self.df = df.reset_index(drop=True)
        if "path" not in self.df.columns:
            raise ValueError("DataFrame must have a 'path' column with DICOM paths")
        self.image_root = Path(image_root) if image_root is not None else None
        self.paths: List[Path] = [resolve_path(p, self.image_root) for p in self.df["path"]]
        self.windows: Tuple[Window, ...] = tuple((float(c), float(w)) for c, w in windows)
        if len(self.windows) != 3:
            raise ValueError("exactly three windows are needed (one per channel)")
        self.image_size = int(image_size)
        self.train = bool(train)
        self.hflip = bool(hflip)
        self.affine_degrees = float(affine_degrees)
        self.affine_translate = float(affine_translate)
        self.affine_scale = float(affine_scale)
        self.noise_std = float(noise_std)

        self.has_labels = all(label in self.df.columns for label in LABELS)
        if self.has_labels:
            self.labels = self.df[list(LABELS)].to_numpy(dtype=np.float32)
        else:
            self.labels = np.zeros((len(self.df), NUM_LABELS), dtype=np.float32)

        if imagenet_norm:
            self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
            self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
        else:
            self._mean = None
            self._std = None

    def __len__(self) -> int:
        return len(self.paths)

    def _augment(self, image: torch.Tensor) -> torch.Tensor:
        if self.hflip and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[-1])
        if self.affine_degrees > 0 or self.affine_translate > 0 or self.affine_scale > 0:
            angle = float(torch.empty(()).uniform_(-self.affine_degrees, self.affine_degrees)) if self.affine_degrees > 0 else 0.0
            max_shift = self.affine_translate * self.image_size
            if max_shift > 0:
                tx = float(torch.empty(()).uniform_(-max_shift, max_shift))
                ty = float(torch.empty(()).uniform_(-max_shift, max_shift))
            else:
                tx = ty = 0.0
            scale = (
                float(torch.empty(()).uniform_(1.0 - self.affine_scale, 1.0 + self.affine_scale))
                if self.affine_scale > 0
                else 1.0
            )
            image = TF.affine(
                image,
                angle=angle,
                translate=[tx, ty],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
            )
        if self.noise_std > 0:
            image = torch.clamp(image + torch.randn_like(image) * self.noise_std, 0.0, 1.0)
        return image

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        array = read_windowed_image(self.paths[index], self.windows)  # [3, H, W] in [0, 1]
        image = torch.from_numpy(array)
        if image.shape[-2:] != (self.image_size, self.image_size):
            image = TF.resize(
                image,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
        if self.train:
            image = self._augment(image)
        if self._mean is not None:
            image = (image - self._mean) / self._std
        target = torch.from_numpy(self.labels[index].copy())
        return image.contiguous(), target


def make_dataloader(
    df: pd.DataFrame,
    image_root: Optional[Union[str, Path]],
    data_cfg: Dict[str, Any],
    *,
    train: bool,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = False,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    """Build a ``DataLoader`` from a config ``data`` section."""
    dataset = ICHSliceDataset(
        df,
        image_root,
        windows=data_cfg["windows"],
        image_size=int(data_cfg["image_size"]),
        train=train,
        imagenet_norm=bool(data_cfg.get("imagenet_norm", True)),
        hflip=bool(data_cfg.get("hflip", True)),
        affine_degrees=float(data_cfg.get("affine_degrees", 0.0)),
        affine_translate=float(data_cfg.get("affine_translate", 0.0)),
        affine_scale=float(data_cfg.get("affine_scale", 0.0)),
        noise_std=float(data_cfg.get("noise_std", 0.0)),
    )
    workers = int(num_workers)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=workers,
        pin_memory=bool(pin_memory),
        drop_last=bool(drop_last),
        persistent_workers=workers > 0,
    )
