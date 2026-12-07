from __future__ import annotations

class ThreeViewConvNeXtV2Spec:
    """Lightweight public specification holder.

    The executable scientific implementation is preserved in the historical scripts
    and restricted archive. This public class records the architecture contract without
    redistributing pretrained weights or checkpoints.
    """
    backbone = "convnextv2_base.fcmae"
    pretrained_source = "timm/convnextv2_base.fcmae"
    views = ("front", "left", "right")
    image_size = 320
    fused_backbone_features = 1024
    penultimate_features = 512
