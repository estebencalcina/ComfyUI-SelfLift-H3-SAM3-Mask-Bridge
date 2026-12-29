# ComfyUI-SelfLift-H3-SAM3-Mask-Bridge

New node name:
**SAM3 Mask → H3 Noise Mask Bridge**

This is intentionally a new custom-node package so it can be installed
alongside older Injector packages without requiring an update/overwrite.

Graph:
SAM/MFM person mask -> Bridge(mask)
H3 AV latent -> Bridge(latent)
Bridge(latent) -> SelfLift H3 SAM3 Mask Adapter -> SelfLiftH3Sampler
