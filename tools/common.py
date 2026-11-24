"""Code shared by the Python tools: decoding, the model contract, the A0 cache
and PNG writing."""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageCms, ImageOps

TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent
MODEL_LOCK = TOOLS_DIR / "MODEL.lock"
PARAMS_JSON = REPO_DIR / "params" / "params.json"
WORK_DIR = Path(os.environ.get("BGREMOVE_WORK", REPO_DIR / "work"))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODEL_SIZE = 1024
EXIF_ORIENTATION = 0x0112

# Has to be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def read_lock(path: Path = MODEL_LOCK) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip()
    return out


def write_lock_value(key: str, value: str, path: Path = MODEL_LOCK) -> None:
    """Set `key = value` in MODEL.lock, leaving comments and other keys alone."""
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.split("#", 1)[0].partition("=")[0].strip() == key:
            lines[i] = f"{key} = {value}"
            break
    else:
        lines.append(f"{key} = {value}")
    path.write_text("\n".join(lines) + "\n")


def load_params(path: Optional[Path] = None) -> dict:
    with open(path or PARAMS_JSON) as f:
        return json.load(f)


@dataclass
class Source:
    """A decoded image with EXIF orientation applied. Treat it as read-only."""

    pixels: np.ndarray  # H x W x C, C is 1 (gray) or 3, uint8 or uint16
    alpha: Optional[np.ndarray]  # H x W, same dtype as pixels
    bits: int
    icc: Optional[bytes]
    exif: Optional[bytes]
    path: Path

    @property
    def height(self) -> int:
        return self.pixels.shape[0]

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def channels(self) -> int:
        return self.pixels.shape[2]

    @property
    def maxval(self) -> int:
        return 65535 if self.bits == 16 else 255


def _png_ihdr(path: Path) -> Optional[tuple[int, int]]:
    """(bit depth, color type), or None if the file isn't a PNG."""
    with open(path, "rb") as f:
        head = f.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return head[24], head[25]


def _is_gray(path: Path, im: Image.Image) -> bool:
    # Pillow opens 16-bit gray+alpha PNGs as RGBA, so read the header instead.
    if im.format == "PNG":
        ihdr = _png_ihdr(path)
        return ihdr is not None and ihdr[1] in (0, 4)
    if im.format == "TIFF":
        return im.tag_v2.get(262) in (0, 1)
    return im.mode in ("L", "LA", "I", "I;16", "I;16B", "I;16L")


def _bit_depth(path: Path, im: Image.Image) -> int:
    if im.mode.startswith("I;16") or im.mode == "I":
        return 16
    if im.format == "PNG":
        return 16 if _png_ihdr(path)[0] == 16 else 8
    if im.format == "TIFF":
        bps = im.tag_v2.get(258, 8)
        return 16 if (bps if isinstance(bps, int) else bps[0]) == 16 else 8
    return 8


def orient_array(a: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF orientation the same way ImageOps.exif_transpose does."""
    if orientation == 2:
        a = a[:, ::-1]
    elif orientation == 3:
        a = a[::-1, ::-1]
    elif orientation == 4:
        a = a[::-1]
    elif orientation == 5:
        a = np.swapaxes(a, 0, 1)
    elif orientation == 6:
        a = np.rot90(a, -1)
    elif orientation == 7:
        a = np.rot90(np.swapaxes(a, 0, 1), 2)
    elif orientation == 8:
        a = np.rot90(a, 1)
    return np.ascontiguousarray(a)


def decode(path: str | os.PathLike) -> Source:
    """Decode at full resolution and apply EXIF orientation.

    Pillow drops 16-bit RGB to 8 bits, so 16-bit PNG and TIFF pixels are read
    with OpenCV and rotated with orient_array.
    """
    path = Path(path)
    im = Image.open(path)
    if im.mode in ("CMYK", "YCbCr", "LAB", "HSV"):
        raise ValueError(f"{path}: unsupported color mode {im.mode}")
    if getattr(im, "n_frames", 1) > 1:
        if im.format != "TIFF":
            raise ValueError(f"{path}: animated images are not supported")
        warnings.warn(f"{path}: multi-page TIFF, using page 1")
    icc = im.info.get("icc_profile") or None
    orientation = int(im.getexif().get(EXIF_ORIENTATION) or 1)
    # Pillow's TIFF "EXIF" is all of IFD0 (strip offsets and so on), so don't copy it.
    exif = None if im.format == "TIFF" else im.info.get("exif")
    bits = _bit_depth(path, im)

    if bits == 16:
        import cv2

        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
        if arr is None or arr.dtype != np.uint16:
            raise ValueError(f"{path}: could not decode 16-bit pixels")
        if arr.ndim == 2:
            arr = arr[:, :, None]
        elif arr.shape[2] == 3:
            arr = arr[:, :, ::-1]
        elif arr.shape[2] == 4:
            arr = arr[:, :, [2, 1, 0, 3]]
        if _is_gray(path, im) and arr.shape[2] >= 3:
            # OpenCV expands gray+alpha to BGRA.
            arr = arr[:, :, [0, 3]] if arr.shape[2] == 4 else arr[:, :, :1]
        arr = orient_array(arr, orientation)
    else:
        im = ImageOps.exif_transpose(im)
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        elif im.mode in ("L", "RGB") and "transparency" in im.info:
            # A tRNS color key is transparency too.
            im = im.convert("LA" if im.mode == "L" else "RGBA")
        elif im.mode == "1":
            im = im.convert("L")
        elif im.mode not in ("L", "LA", "RGB", "RGBA"):
            im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
        arr = np.asarray(im)
        if arr.ndim == 2:
            arr = arr[:, :, None]

    if arr.shape[2] in (2, 4):
        pixels, alpha = np.ascontiguousarray(arr[:, :, :-1]), np.ascontiguousarray(arr[:, :, -1])
        alpha.setflags(write=False)
    else:
        pixels, alpha = np.ascontiguousarray(arr), None
    pixels.setflags(write=False)
    return Source(pixels, alpha, bits, icc, exif, path)


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_8bit(a: np.ndarray) -> np.ndarray:
    """round(v / 257) for 16-bit input; 8-bit passes through."""
    if a.dtype == np.uint8:
        return a
    return ((a.astype(np.uint32) * 2 + 257) // 514).astype(np.uint8)


def is_srgb_profile(icc: Optional[bytes]) -> bool:
    """True for no profile, or one whose description mentions sRGB."""
    if not icc:
        return True
    try:
        desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))) or ""
    except (OSError, ImageCms.PyCMSError):
        return True
    return "srgb" in desc.lower()


def model_image(src: Source) -> Image.Image:
    """The 1024x1024 8-bit sRGB copy the model sees.

    8-bit values, PIL bilinear resize (stretched), then conversion to sRGB if
    the source has some other profile.
    """
    px = to_8bit(src.pixels)
    gray = px.shape[2] == 1
    im = Image.fromarray(px[:, :, 0] if gray else px, "L" if gray else "RGB")
    im = im.resize((MODEL_SIZE, MODEL_SIZE), Image.BILINEAR)
    if not is_srgb_profile(src.icc):
        try:
            prof = ImageCms.ImageCmsProfile(io.BytesIO(src.icc))
            if (prof.profile.xcolor_space.strip() == "GRAY") != gray:
                warnings.warn(f"{src.path}: ICC profile doesn't match the image's channels, ignoring it")
            else:
                im = ImageCms.profileToProfile(
                    im, prof, ImageCms.createProfile("sRGB"),
                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, outputMode="RGB")
        except (OSError, ImageCms.PyCMSError) as e:
            warnings.warn(f"{src.path}: ICC conversion failed ({e}), treating it as sRGB")
    return im.convert("RGB")


def model_input(src: Source):
    """1x3x1024x1024 float32 tensor, ImageNet-normalized."""
    from torchvision import transforms

    t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return t(model_image(src)).unsqueeze(0)


def pick_device(name: str) -> str:
    import torch

    mps = torch.backends.mps.is_available()
    if name == "auto":
        return "mps" if mps else "cpu"
    if name == "mps" and not mps:
        raise RuntimeError("MPS is not available")
    return name


VARIANTS = ("general", "lite")


def lock_key(key: str, variant: str = "general") -> str:
    """The MODEL.lock key for a model variant; lite's keys have a lite_ prefix."""
    return key if variant == "general" else f"{variant}_{key}"


def load_model(device: str = "cpu", variant: str = "general"):
    """BiRefNet at the pinned revision, in FP32 and eval mode."""
    import torch
    from transformers import AutoModelForImageSegmentation

    lock = read_lock()
    model = AutoModelForImageSegmentation.from_pretrained(
        lock[lock_key("hf_repo", variant)], trust_remote_code=True, revision=lock[lock_key("hf_revision", variant)])
    return model.to(torch.float32).eval().to(device)


def run_model(model, x, device: str = "cpu") -> np.ndarray:
    """Sigmoid of the last decoder output, as a 1024x1024 float32 array."""
    import torch

    with torch.inference_mode():
        out = model(x.to(device))[-1].sigmoid()
    return out[0, 0].float().cpu().numpy()


def a0_cache_path(image_path: str | os.PathLike) -> Path:
    root = Path(os.environ.get("BGREMOVE_A0_CACHE", WORK_DIR / "a0_cache"))
    return root / read_lock()["hf_revision"][:12] / f"{file_sha256(image_path)}.npy"


def load_cached_a0(image_path: str | os.PathLike) -> np.ndarray:
    p = a0_cache_path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"no cached A0 for {image_path}; run tools/infer_ref.py on it first")
    return np.load(p)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def write_png(path: str | os.PathLike, arr: np.ndarray, icc: Optional[bytes] = None,
              exif: Optional[bytes] = None, level: int = 2) -> None:
    """Write an H x W x C (C = 1..4) uint8 or uint16 array as PNG.

    8-bit goes through Pillow. Pillow can't write 16-bit color PNGs, so those
    are written by hand (filter type 0 on every row).
    """
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape
    if arr.dtype == np.uint8:
        im = Image.fromarray(arr[:, :, 0] if c == 1 else arr, {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}[c])
        extra = {}
        if icc:
            extra["icc_profile"] = icc
        if exif:
            extra["exif"] = exif
        im.save(path, format="PNG", compress_level=level, **extra)
        return
    if arr.dtype != np.uint16:
        raise TypeError(f"unsupported dtype {arr.dtype}")

    color_type = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    chunks = [_png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0))]
    if icc:
        chunks.append(_png_chunk(b"iCCP", b"icc\x00\x00" + zlib.compress(icc, 9)))
    if exif:
        chunks.append(_png_chunk(b"eXIf", exif.removeprefix(b"Exif\x00\x00")))
    rows = arr.astype(">u2").reshape(h, w * c).view(np.uint8)
    data = zlib.compress(np.hstack([np.zeros((h, 1), np.uint8), rows]).tobytes(), level)
    step = 1 << 18
    chunks += [_png_chunk(b"IDAT", data[i:i + step]) for i in range(0, len(data), step)]
    chunks.append(_png_chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + b"".join(chunks))


def exif_with_orientation_1(exif: Optional[bytes]) -> Optional[bytes]:
    """The EXIF block with orientation reset to 1, since the pixels are already rotated."""
    if not exif:
        return None
    ex = Image.Exif()
    ex.load(exif)
    if EXIF_ORIENTATION in ex:
        ex[EXIF_ORIENTATION] = 1
    return ex.tobytes()
