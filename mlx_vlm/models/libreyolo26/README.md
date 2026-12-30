# LibreYOLO26

Native, pure MLX implementation of [LibreYOLO26](https://github.com/LibreYOLO/libreyolo26)
(Apache-2.0) covering all five tasks (`det`, `seg`, `pose`, `obb`, `cls`) and all model
scales (`n`, `s`, `m`, `l`, `xl`, plus `2xl`). Inference requires **zero PyTorch and zero `timm`**.

## Highlights

- **Pure MLX NHWC backbone**: PP-HGNetv2 (`b0`–`b6`) with `FastStem` (for `n`) and exact asymmetric `StemV2` padding (for `s`–`2xl`).
- **Fused Conv+BN inference**: `convert.py` analytically folds `BatchNorm2d` into `Conv2d` (FP64 math) and folds DCC `BatchNorm1d` into `pose_to_kpts_fc`. Training-only auxiliary heads (`sem_aux`, `kpt_hm_aux`, `kpt_proxy_preds`, `sigma_fc`) are stripped at conversion time.
- **Full 5-task parity**:
  - `det`: Decoupled anchor-free direct signed LTRB regression (`80` COCO classes)
  - `seg`: `v3_edge` prototype basis + mask IoU rescoring
  - `pose`: P4/P5 decoupled tower + RTMO-style `DynamicCoordinateClassifier` + OKS rescoring
  - `obb`: 2D orientation vector `(u, v)` + exact rotated polygon NMS (`cv2.rotatedRectangleIntersection`)
  - `cls`: Global average pool + linear head (`1000` ImageNet classes)
- **Zero-copy VLM chaining**: `crop_detections(result)` returns in-memory PIL crops ready for `mlx_vlm.generate()`.

## Convert official checkpoints

Conversion requires `torch` at conversion time only; inference does not.

```sh
python -m mlx_vlm.models.libreyolo26.convert \
  --ckpt LibreYOLO26m.pt \
  --output ./libreyolo26m-mlx
```

Supported checkpoints follow the official naming on Hugging Face under `LibreYOLO/`:
`LibreYOLO26{n,s,m,l,xl}{,-seg,-pose,-obb,-cls}.pt` (and `-obj365.pt`).

## Python API

```python
from mlx_vlm.models.libreyolo26 import draw_results, load_model, predict

model = load_model("./libreyolo26m-mlx")
result = predict(model, "image.jpg", conf_threshold=0.25)
draw_results(result).save("output.png")
```

## Chain detection into `mlx-vlm`

```python
from mlx_vlm import generate, load
from mlx_vlm.models.libreyolo26 import crop_detections, load_model, predict
from mlx_vlm.prompt_utils import apply_chat_template

detector = load_model("./libreyolo26m-mlx")
det = predict(detector, "scene.jpg", conf_threshold=0.3)
crop_img, label, score, box = crop_detections(det)[0]

vlm, processor = load("mlx-community/Qwen2.5-VL-3B-Instruct-4bit")
prompt = apply_chat_template(processor, vlm.config, f"Describe this {label}.", num_images=1)
output = generate(vlm, processor, prompt, image=crop_img, max_tokens=64, temperature=0.0)
print(output.text)
```

## License & References

- Model architecture and weights: [LibreYOLO/libreyolo26](https://github.com/LibreYOLO/libreyolo26) — Apache-2.0
- `mlx-vlm` integration follows `mlx_vlm/models/yolo11` conventions.
