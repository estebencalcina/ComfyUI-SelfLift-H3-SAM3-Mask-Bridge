import torch
import torch.nn.functional as F

try:
    import numpy as np
except Exception:
    np = None

try:
    from PIL import Image
except Exception:
    Image = None


class SelfLiftH3SAM3MaskBridge:
    """Bridge a SAM/MFM MASK into the nested H3 LATENT noise_mask."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "mask": ("MASK",),
            },
            "optional": {
                "threshold": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "invert_mask": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("LATENT", "MASK")
    RETURN_NAMES = ("latent", "mask")
    FUNCTION = "bridge"
    CATEGORY = "MiniMax H3/SAM3"

    @staticmethod
    def _video_shape(samples):
        if not getattr(samples, "is_nested", False):
            raise ValueError(
                "Expected nested H3 video+audio samples in the LATENT input."
            )

        streams = list(samples.unbind())
        if len(streams) != 2:
            raise ValueError(f"Expected 2 H3 streams, got {len(streams)}.")

        video, audio = streams
        if not isinstance(video, torch.Tensor) or not isinstance(audio, torch.Tensor):
            raise ValueError("H3 streams must be torch tensors.")

        if video.ndim != 5:
            raise ValueError(f"Expected video BCTHW, got {tuple(video.shape)}.")
        if audio.ndim != 4:
            raise ValueError(f"Expected audio BCST, got {tuple(audio.shape)}.")

        return tuple(video.shape)

    def _to_tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x

        if np is not None and isinstance(x, np.ndarray):
            return torch.from_numpy(x)

        if Image is not None and isinstance(x, Image.Image):
            arr = np.asarray(x) if np is not None else None
            if arr is None:
                raise ValueError("Could not convert PIL mask.")
            if arr.ndim == 3:
                arr = arr[..., 0]
            return torch.from_numpy(arr)

        if isinstance(x, dict):
            for key in ("mask", "masks", "data", "value", "tensor"):
                if key in x:
                    return self._to_tensor(x[key])
            raise ValueError(f"Unsupported mask dict keys: {list(x.keys())[:20]}")

        if isinstance(x, (list, tuple)):
            if not x:
                raise ValueError("Mask list is empty.")
            items = [self._to_tensor(v) for v in x]
            try:
                return torch.stack(items, dim=0)
            except Exception as exc:
                raise ValueError(
                    f"Could not stack per-frame masks; first item type={type(x[0]).__name__}"
                ) from exc

        if np is not None and hasattr(x, "__array__"):
            return torch.from_numpy(np.asarray(x))

        raise ValueError(
            f"Unsupported mask object type: {type(x).__name__}; "
            f"value={repr(x)[:160]}"
        )

    def _normalize(self, mask, batch, t, h, w):
        m = self._to_tensor(mask)

        if m.numel() == 0:
            raise ValueError("SAM/MFM returned an empty mask.")

        m = m.float()

        # Normalize common ComfyUI/custom-node layouts.
        if m.ndim == 2:               # H,W
            m = m.unsqueeze(0).unsqueeze(0)      # B,T,H,W
        elif m.ndim == 3:             # T,H,W or B,H,W
            if batch > 1 and m.shape[0] == batch:
                m = m.unsqueeze(1)               # B,1,H,W
            else:
                m = m.unsqueeze(0)               # 1,T,H,W
        elif m.ndim == 4:             # B,T,H,W
            pass
        elif m.ndim == 5:             # B,1,T,H,W
            if m.shape[1] != 1:
                raise ValueError(f"Expected channel=1 in 5D mask, got {tuple(m.shape)}")
            m = m[:, 0]
        else:
            raise ValueError(f"Unsupported mask shape {tuple(m.shape)}")

        if m.shape[0] not in (1, batch):
            raise ValueError(
                f"Mask batch {m.shape[0]} incompatible with H3 batch {batch}."
            )

        if m.shape[0] == 1 and batch > 1:
            m = m.expand(batch, -1, -1, -1)

        m = m.unsqueeze(1)  # B,1,T,H,W

        if tuple(m.shape[-3:]) != (t, h, w):
            m = F.interpolate(
                m,
                size=(t, h, w),
                mode="trilinear",
                align_corners=False,
            )

        m = m.clamp(0.0, 1.0).contiguous()

        if not torch.isfinite(m).all().item():
            raise ValueError("Mask contains NaN/Inf.")

        return m

    def bridge(self, latent, mask, threshold=0.0, invert_mask=False):
        if not isinstance(latent, dict) or "samples" not in latent:
            raise ValueError("Expected a ComfyUI LATENT dictionary.")

        result = latent.copy()
        batch, _c, t, h, w = self._video_shape(result["samples"])

        m = self._normalize(mask, batch, t, h, w)

        if invert_mask:
            m = 1.0 - m

        if threshold > 0.0:
            m = (m >= threshold).float()

        result["noise_mask"] = m

        print(
            "[SelfLiftH3SAM3MaskBridge] "
            f"mask_type={type(mask).__name__} "
            f"noise_mask={tuple(m.shape)}"
        )

        return (result, m)


NODE_CLASS_MAPPINGS = {
    "SelfLiftH3SAM3MaskBridge": SelfLiftH3SAM3MaskBridge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SelfLiftH3SAM3MaskBridge": "SAM3 Mask → H3 Noise Mask Bridge",
}
