"""Configuration and scale presets for LibreYOLO26 (n/s/m/l/xl/2xl x 5 tasks)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# timm PP-HGNetv2 backbone specifications:
# stem_chs: (mid_ch, out_ch)
# stage*: (in_ch, mid_ch, out_ch, block_num, downsample, light_block, kernel_size, layer_num)
HGNETV2_CFGS: Dict[str, Dict[str, Any]] = {
    "hgnetv2_b0": {
        "stem_chs": (16, 16),
        "stages": (
            (16, 16, 64, 1, False, False, 3, 3),
            (64, 32, 256, 1, True, False, 3, 3),
            (256, 64, 512, 2, True, True, 5, 3),
            (512, 128, 1024, 1, True, True, 5, 3),
        ),
        "has_lab": True,
    },
    "hgnetv2_b1": {
        "stem_chs": (24, 32),
        "stages": (
            (32, 32, 64, 1, False, False, 3, 3),
            (64, 48, 256, 1, True, False, 3, 3),
            (256, 96, 512, 2, True, True, 5, 3),
            (512, 192, 1024, 1, True, True, 5, 3),
        ),
        "has_lab": True,
    },
    "hgnetv2_b2": {
        "stem_chs": (24, 32),
        "stages": (
            (32, 32, 96, 1, False, False, 3, 4),
            (96, 64, 384, 1, True, False, 3, 4),
            (384, 128, 768, 3, True, True, 5, 4),
            (768, 256, 1536, 1, True, True, 5, 4),
        ),
        "has_lab": True,
    },
    "hgnetv2_b3": {
        "stem_chs": (24, 32),
        "stages": (
            (32, 32, 128, 1, False, False, 3, 5),
            (128, 64, 512, 1, True, False, 3, 5),
            (512, 128, 1024, 3, True, True, 5, 5),
            (1024, 256, 2048, 1, True, True, 5, 5),
        ),
        "has_lab": True,
    },
    "hgnetv2_b4": {
        "stem_chs": (32, 48),
        "stages": (
            (48, 48, 128, 1, False, False, 3, 6),
            (128, 96, 512, 1, True, False, 3, 6),
            (512, 192, 1024, 3, True, True, 5, 6),
            (1024, 384, 2048, 1, True, True, 5, 6),
        ),
        "has_lab": False,
    },
    "hgnetv2_b5": {
        "stem_chs": (32, 64),
        "stages": (
            (64, 64, 128, 1, False, False, 3, 6),
            (128, 128, 512, 2, True, False, 3, 6),
            (512, 256, 1024, 5, True, True, 5, 6),
            (1024, 512, 2048, 2, True, True, 5, 6),
        ),
        "has_lab": False,
    },
    "hgnetv2_b6": {
        "stem_chs": (48, 96),
        "stages": (
            (96, 96, 192, 2, False, False, 3, 6),
            (192, 192, 512, 3, True, False, 3, 6),
            (512, 384, 1024, 6, True, True, 5, 6),
            (1024, 768, 2048, 3, True, True, 5, 6),
        ),
        "has_lab": False,
    },
}

# Official released-config ladder matching LibreYOLO/libreyolo26 configs/*/*.yaml
SIZE_PRESETS: Dict[str, Dict[str, Any]] = {
    "n": {
        "backbone": "hgnetv2_b0.ssld_stage2_ft_in1k",
        "fast_stem": True,
        "fast_stem_act": "relu",
        "fast_stem_mid_ch": 24,
        "fast_stem_refine": False,
        "strip_lab": True,
        "neck_channels": [64, 128, 192],
        "neck_depth": 1,
        "pan_p5_context": "none",
        "p2_bridge": "none",
        "head_box_widths": [48, 64, 64],
        "head_cls_widths": [64, 96, 128],
    },
    "s": {
        "backbone": "hgnetv2_b2.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "strip_lab": True,
        "neck_channels": [128, 192, 256],
        "neck_depth": 1,
        "pan_p5_context": "peg_bn_attn",
        "p2_bridge": "none",
        "head_box_widths": None,
        "head_cls_widths": None,
    },
    "m": {
        "backbone": "hgnetv2_b2.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "strip_lab": True,
        "neck_channels": [192, 256, 320],
        "neck_depth": 2,
        "pan_p5_context": "peg_bn_attn",
        "p2_bridge": "none",
        "head_box_widths": None,
        "head_cls_widths": None,
    },
    "l": {
        "backbone": "hgnetv2_b4.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "strip_lab": False,
        "neck_channels": [256, 384, 512],
        "neck_depth": 3,
        "pan_p5_context": "peg_bn_attn",
        "p2_bridge": "box",
        "head_box_widths": [64, 96, 128],
        "head_cls_widths": [256, 320, 384],
    },
    "xl": {
        "backbone": "hgnetv2_b5.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "strip_lab": False,
        "neck_channels": [304, 432, 544],
        "neck_depth": 3,
        "pan_p5_context": "peg_bn_attn",
        "p2_bridge": "box",
        "head_box_widths": [96, 128, 160],
        "head_cls_widths": [304, 368, 432],
    },
    "2xl": {
        "backbone": "hgnetv2_b6.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "strip_lab": False,
        "neck_channels": [384, 512, 640],
        "neck_depth": 3,
        "pan_p5_context": "peg_bn_attn",
        "p2_bridge": "box",
        "head_box_widths": None,
        "head_cls_widths": None,
    },
}

CLS_SIZE_PRESETS: Dict[str, Dict[str, Any]] = {
    "n": {
        "backbone": "hgnetv2_b0.ssld_stage2_ft_in1k",
        "fast_stem": True,
        "fast_stem_mid_ch": 24,
        "strip_lab": True,
    },
    "s": {
        "backbone": "hgnetv2_b1.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "fast_stem_mid_ch": 24,
        "strip_lab": True,
    },
    "m": {
        "backbone": "hgnetv2_b2.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "fast_stem_mid_ch": 32,
        "strip_lab": True,
    },
    "l": {
        "backbone": "hgnetv2_b4.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "fast_stem_mid_ch": 32,
        "strip_lab": False,
    },
    "xl": {
        "backbone": "hgnetv2_b5.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "fast_stem_mid_ch": 32,
        "strip_lab": False,
    },
    "2xl": {
        "backbone": "hgnetv2_b6.ssld_stage2_ft_in1k",
        "fast_stem": False,
        "fast_stem_mid_ch": 48,
        "strip_lab": False,
    },
}

TASK_ALIASES: Dict[str, str] = {
    "det": "det",
    "detect": "det",
    "seg": "seg",
    "segment": "seg",
    "pose": "pose",
    "obb": "obb",
    "cls": "cls",
    "classify": "cls",
}

SEG_PRESETS: Dict[str, Dict[str, Any]] = {
    "n": {
        "num_masks": 32,
        "proto_ch": 48,
        "proto_block": "dw_pw",
        "mask_ch": 48,
        "mask_iou_alpha": 0.65,
    },
    "s": {
        "num_masks": 64,
        "proto_ch": 96,
        "proto_block": "hybrid",
        "mask_ch": 64,
        "mask_iou_alpha": 0.65,
    },
    "m": {
        "num_masks": 64,
        "proto_ch": 128,
        "proto_block": "hybrid",
        "mask_ch": 96,
        "mask_iou_alpha": 0.35,
    },
    "l": {
        "num_masks": 64,
        "proto_ch": 160,
        "proto_block": "hybrid",
        "mask_ch": 112,
        "mask_iou_alpha": 0.65,
    },
    "xl": {
        "num_masks": 80,
        "proto_ch": 192,
        "proto_block": "hybrid",
        "mask_ch": 128,
        "mask_iou_alpha": 0.65,
    },
}

POSE_PRESETS: Dict[str, Dict[str, Any]] = {
    "n": {
        "kpt_ch": 112,
        "pose_dcc_in_ch": 112,
        "pose_dcc_feat_ch": 96,
        "pose_dcc_bins": [160, 224],
        "pose_oks_alpha": 0.8,
    },
    "s": {
        "kpt_ch": 192,
        "pose_dcc_in_ch": 192,
        "pose_dcc_feat_ch": 128,
        "pose_dcc_bins": [192, 256],
        "pose_oks_alpha": 0.8,
    },
    "m": {
        "kpt_ch": 256,
        "pose_dcc_in_ch": 256,
        "pose_dcc_feat_ch": 128,
        "pose_dcc_bins": [192, 256],
        "pose_oks_alpha": 0.55,
    },
    "l": {
        "kpt_ch": 256,
        "pose_dcc_in_ch": 256,
        "pose_dcc_feat_ch": 128,
        "pose_dcc_bins": [192, 256],
        "pose_oks_alpha": 0.8,
    },
    "xl": {
        "kpt_ch": 256,
        "pose_dcc_in_ch": 256,
        "pose_dcc_feat_ch": 128,
        "pose_dcc_bins": [192, 256],
        "pose_oks_alpha": 0.8,
    },
}

OBB_PRESETS: Dict[str, Dict[str, Any]] = {
    "n": {"obb_angle_ch": 32},
    "s": {"obb_angle_ch": 48},
    "m": {"obb_angle_ch": 48},
    "l": {"obb_angle_ch": 64},
    "xl": {"obb_angle_ch": 64},
}


def resolve_task(task: str) -> str:
    key = str(task).strip().lower()
    if key not in TASK_ALIASES:
        raise ValueError(
            f"Unknown task={task!r}; choose from {sorted(set(TASK_ALIASES.values()))}"
        )
    return TASK_ALIASES[key]


def resolve_backbone_key(backbone_name: str) -> str:
    key = str(backbone_name).strip().lower().split(".")[0]
    if key not in HGNETV2_CFGS:
        raise ValueError(
            f"Unsupported backbone={backbone_name!r}; expected one of {sorted(HGNETV2_CFGS)}"
        )
    return key


@dataclass
class LibreYOLO26Config:
    """Unified configuration for LibreYOLO26 det/seg/pose/obb/cls checkpoints."""

    model_type: str = "libreyolo26"
    task: str = "det"
    size: str = "m"
    backbone: str = "hgnetv2_b2.ssld_stage2_ft_in1k"
    num_classes: int = 80
    imgsz: int = 640
    nms_iou: Optional[float] = 0.7
    fused: bool = True
    normalize_input: bool = False
    eval_crop_pct: float = 0.875
    names: Dict[int, str] = field(default_factory=dict)

    # Backbone options
    fast_stem: bool = False
    fast_stem_act: str = "relu"
    fast_stem_mid_ch: int = 32
    fast_stem_refine: bool = False
    backbone_trim_s2: int = 0
    strip_lab: bool = True

    # Neck options
    p2_fusion: bool = False
    p2_bridge: str = "none"
    neck_type: str = "csp"
    neck_act: str = "silu"
    neck_depth: int = 2
    neck_stage_depths: Optional[List[int]] = None
    neck_channels: List[int] = field(default_factory=lambda: [192, 256, 320])
    neck_down: str = "scdown"
    neck_up4_mode: str = "nearest"
    csp_shortcut: bool = False
    sppf_shortcut: bool = True
    p5_context: str = "peg_bn_attn"
    pan_p5_context: str = "peg_bn_attn"
    pan5_hidden: int = 0
    dense_p45: bool = False

    # Detection head options
    head_type: str = "dw_cls"
    head_act: str = "silu"
    dense_p45_cls: bool = False
    head_cls_widths: Optional[List[int]] = None
    head_box_widths: Optional[List[int]] = None
    head_p3_dw_k: int = 3
    signed_ltrb: bool = True

    # Segmentation head options
    num_masks: int = 0
    proto_fusion: str = "v3_edge"
    proto_ch: int = 0
    proto_block: str = "hybrid"
    mask_ch: int = 0
    mask_tower_type: str = "stride_aware"
    box_to_mask: bool = False
    mask_iou: bool = False
    mask_iou_alpha: float = 0.0

    # Pose head options
    num_keypoints: int = 0
    kpt_ch: int = 0
    kpt_blocks: int = 3
    kpt_tower_type: str = "dense"
    box_to_kpt: bool = False
    pose_oks_iou: bool = False
    pose_oks_alpha: float = 0.0
    pose_p45_only: bool = False
    pose_dcc: bool = False
    pose_dcc_in_ch: int = 0
    pose_dcc_feat_ch: int = 128
    pose_dcc_bins: List[int] = field(default_factory=lambda: [192, 256])

    # OBB head options
    obb_angle_ch: int = 0
    obb_angle_tower_type: str = "dense"
    box_to_angle: bool = False
    obb_iou: bool = False
    obb_iou_alpha: float = 0.0

    # Classification head options
    head_dim: int = 0

    @classmethod
    def from_preset(
        cls,
        size: str = "m",
        task: str = "det",
        num_classes: Optional[int] = None,
        fused: bool = True,
        **overrides: Any,
    ) -> "LibreYOLO26Config":
        size_k = str(size).strip().lower()
        if size_k == "xxl":
            size_k = "2xl"
        task_k = resolve_task(task)

        if task_k == "cls":
            if size_k not in CLS_SIZE_PRESETS:
                raise ValueError(
                    f"Unknown cls size={size!r}; valid={sorted(CLS_SIZE_PRESETS)}"
                )
            preset = CLS_SIZE_PRESETS[size_k]
            kwargs: Dict[str, Any] = {
                "task": "cls",
                "size": size_k,
                "backbone": preset["backbone"],
                "num_classes": 1000 if num_classes is None else int(num_classes),
                "imgsz": 224,
                "nms_iou": None,
                "fused": fused,
                "normalize_input": True,
                "fast_stem": preset["fast_stem"],
                "fast_stem_mid_ch": preset["fast_stem_mid_ch"],
                "strip_lab": preset["strip_lab"],
                "head_dim": 0,
            }
        else:
            if size_k not in SIZE_PRESETS:
                raise ValueError(f"Unknown size={size!r}; valid={sorted(SIZE_PRESETS)}")
            preset = SIZE_PRESETS[size_k]
            kwargs = {
                "task": task_k,
                "size": size_k,
                "backbone": preset["backbone"],
                "num_classes": (
                    (15 if task_k == "obb" else 1 if task_k == "pose" else 80)
                    if num_classes is None
                    else int(num_classes)
                ),
                "imgsz": 1024 if task_k == "obb" else 640,
                "nms_iou": 0.45 if task_k == "obb" else 0.7,
                "fused": fused,
                "normalize_input": False,
                "fast_stem": preset.get("fast_stem", False),
                "fast_stem_act": preset.get("fast_stem_act", "relu"),
                "fast_stem_mid_ch": preset.get("fast_stem_mid_ch", 32),
                "fast_stem_refine": preset.get("fast_stem_refine", False),
                "strip_lab": preset.get("strip_lab", True),
                "neck_channels": list(preset["neck_channels"]),
                "neck_depth": int(preset["neck_depth"]),
                "pan_p5_context": preset.get("pan_p5_context", "peg_bn_attn"),
                "p2_bridge": preset.get("p2_bridge", "none"),
                "head_box_widths": (
                    list(preset["head_box_widths"])
                    if preset.get("head_box_widths")
                    else None
                ),
                "head_cls_widths": (
                    list(preset["head_cls_widths"])
                    if preset.get("head_cls_widths")
                    else None
                ),
            }
            if task_k == "seg":
                seg_p = SEG_PRESETS.get(size_k, SEG_PRESETS["m"])
                kwargs.update(
                    proto_fusion="v3_edge",
                    mask_tower_type="stride_aware",
                    box_to_mask=True,
                    mask_iou=True,
                    **seg_p,
                )
            elif task_k == "pose":
                pose_p = POSE_PRESETS.get(size_k, POSE_PRESETS["m"])
                kwargs.update(
                    num_keypoints=17,
                    kpt_blocks=3,
                    kpt_tower_type="dense",
                    box_to_kpt=True,
                    pose_p45_only=True,
                    pose_dcc=True,
                    pose_oks_iou=True,
                    p2_bridge="none",
                    **pose_p,
                )
            elif task_k == "obb":
                obb_p = OBB_PRESETS.get(size_k, OBB_PRESETS["m"])
                kwargs.update(
                    obb_angle_tower_type="dense",
                    box_to_angle=True,
                    obb_iou=True,
                    obb_iou_alpha=0.7,
                    **obb_p,
                )
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LibreYOLO26Config":
        raw = dict(data)
        arch = raw.get("arch", {}) if isinstance(raw.get("arch"), dict) else {}
        merged: Dict[str, Any] = {**arch, **raw}
        task = resolve_task(merged.get("task", "det"))
        merged["task"] = task
        if "nc" in merged and "num_classes" not in merged:
            merged["num_classes"] = int(merged["nc"])
        if "names" in merged and isinstance(merged["names"], dict):
            merged["names"] = {int(k): str(v) for k, v in merged["names"].items()}
        elif "names" not in merged:
            merged["names"] = {}
        if task == "cls" and "normalize_input" not in merged:
            merged["normalize_input"] = True
        valid = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in merged.items() if k in valid}
        if filtered.get("neck_channels") is not None:
            filtered["neck_channels"] = [int(c) for c in filtered["neck_channels"]]
        if filtered.get("head_cls_widths") is not None:
            filtered["head_cls_widths"] = [int(c) for c in filtered["head_cls_widths"]]
        if filtered.get("head_box_widths") is not None:
            filtered["head_box_widths"] = [int(c) for c in filtered["head_box_widths"]]
        if filtered.get("neck_stage_depths") is not None:
            filtered["neck_stage_depths"] = [
                int(c) for c in filtered["neck_stage_depths"]
            ]
        if filtered.get("pose_dcc_bins") is not None:
            bins = filtered["pose_dcc_bins"]
            if isinstance(bins, str):
                filtered["pose_dcc_bins"] = [
                    int(x.strip()) for x in bins.split(",") if x.strip()
                ]
            else:
                filtered["pose_dcc_bins"] = [int(x) for x in bins]
        if task != "seg":
            filtered["num_masks"] = 0
        if task != "pose":
            filtered["num_keypoints"] = 0
        if task != "obb":
            filtered["obb_angle_ch"] = 0
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_type": self.model_type,
            "task": self.task,
            "size": self.size,
            "backbone": self.backbone,
            "num_classes": self.num_classes,
            "imgsz": self.imgsz,
            "nms_iou": self.nms_iou,
            "fused": self.fused,
            "normalize_input": self.normalize_input,
            "eval_crop_pct": self.eval_crop_pct,
            "names": {str(k): v for k, v in self.names.items()},
            "fast_stem": self.fast_stem,
            "fast_stem_act": self.fast_stem_act,
            "fast_stem_mid_ch": self.fast_stem_mid_ch,
            "fast_stem_refine": self.fast_stem_refine,
            "backbone_trim_s2": self.backbone_trim_s2,
            "strip_lab": self.strip_lab,
            "p2_fusion": self.p2_fusion,
            "p2_bridge": self.p2_bridge,
            "neck_type": self.neck_type,
            "neck_act": self.neck_act,
            "neck_depth": self.neck_depth,
            "neck_stage_depths": self.neck_stage_depths,
            "neck_channels": list(self.neck_channels),
            "neck_down": self.neck_down,
            "neck_up4_mode": self.neck_up4_mode,
            "csp_shortcut": self.csp_shortcut,
            "sppf_shortcut": self.sppf_shortcut,
            "p5_context": self.p5_context,
            "pan_p5_context": self.pan_p5_context,
            "pan5_hidden": self.pan5_hidden,
            "dense_p45": self.dense_p45,
            "head_type": self.head_type,
            "head_act": self.head_act,
            "dense_p45_cls": self.dense_p45_cls,
            "head_cls_widths": self.head_cls_widths,
            "head_box_widths": self.head_box_widths,
            "head_p3_dw_k": self.head_p3_dw_k,
            "signed_ltrb": self.signed_ltrb,
            "num_masks": self.num_masks,
            "proto_fusion": self.proto_fusion,
            "proto_ch": self.proto_ch,
            "proto_block": self.proto_block,
            "mask_ch": self.mask_ch,
            "mask_tower_type": self.mask_tower_type,
            "box_to_mask": self.box_to_mask,
            "mask_iou": self.mask_iou,
            "mask_iou_alpha": self.mask_iou_alpha,
            "num_keypoints": self.num_keypoints,
            "kpt_ch": self.kpt_ch,
            "kpt_blocks": self.kpt_blocks,
            "kpt_tower_type": self.kpt_tower_type,
            "box_to_kpt": self.box_to_kpt,
            "pose_oks_iou": self.pose_oks_iou,
            "pose_oks_alpha": self.pose_oks_alpha,
            "pose_p45_only": self.pose_p45_only,
            "pose_dcc": self.pose_dcc,
            "pose_dcc_in_ch": self.pose_dcc_in_ch,
            "pose_dcc_feat_ch": self.pose_dcc_feat_ch,
            "pose_dcc_bins": list(self.pose_dcc_bins),
            "obb_angle_ch": self.obb_angle_ch,
            "obb_angle_tower_type": self.obb_angle_tower_type,
            "box_to_angle": self.box_to_angle,
            "obb_iou": self.obb_iou,
            "obb_iou_alpha": self.obb_iou_alpha,
            "head_dim": self.head_dim,
        }
