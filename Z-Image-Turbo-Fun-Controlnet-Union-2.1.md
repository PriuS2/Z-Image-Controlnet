# Z-Image-Turbo-Fun-Controlnet-Union-2.1 완벽 가이드

> **참조**: [Hugging Face Model Card](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1)

## 목차
- [개요](#개요)
- [모델 버전 및 특징](#모델-버전-및-특징)
- [설치](#설치)
- [디렉토리 구조](#디렉토리-구조)
- [지원 기능](#지원-기능)
- [사용 예제](#사용-예제)
  - [ControlNet 이미지 생성](#1-controlnet-이미지-생성-t2i-control)
  - [Inpainting + ControlNet](#2-inpainting--controlnet)
  - [Super Resolution (Tile)](#3-super-resolution-tile)
- [파라미터 상세 설명](#파라미터-상세-설명)
- [최적화 가이드](#최적화-가이드)
- [Control Scale & Steps 가이드](#control-scale--steps-가이드)
- [주의사항](#주의사항)

---

## 개요

Z-Image-Turbo-Fun-Controlnet-Union-2.1은 Alibaba PAI에서 개발한 **다중 제어 조건을 지원하는 ControlNet 모델**입니다. 15개의 레이어 블록과 2개의 refiner 레이어 블록에 ControlNet이 적용되어 있으며, Canny, HED, Depth, Pose, MLSD 등 다양한 제어 조건을 지원합니다.

### 핵심 특징
- **다중 제어 조건 지원**: Canny, HED, Depth, Pose, MLSD
- **Inpainting 모드 지원**
- **8-step 증류 모델**로 빠른 추론 가능
- **Tile 모델**을 통한 Super Resolution (최대 2048x2048)
- **최적 control_context_scale 범위**: 0.65 ~ 0.90

---

## 모델 버전 및 특징

| 파일명 | 설명 | 권장 스텝 |
|--------|------|-----------|
| `Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors` | 8-step 증류 모델. 더 선명하고 합리적인 구도 생성 | **8 steps** |
| `Z-Image-Turbo-Fun-Controlnet-Tile-2.1-8steps.safetensors` | Super Resolution용 Tile 모델. 최대 2048x2048 지원 | **8 steps** |
| `Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors` | 2.0 typo 수정 후 재학습. 더 빠른 단일 스텝 속도 | 10-30+ steps |

> ⚠️ **버전 2.1 vs 2.1-8steps**: 8-step 모델은 8 스텝에서 최적화된 결과를 보입니다. 일반 2.1 모델은 control strength가 높아질수록 더 많은 스텝이 필요합니다.

---

## 설치

### 1. 저장소 클론 및 의존성 설치

```bash
# 저장소 클론
git clone https://github.com/aigc-apps/VideoX-Fun.git
cd VideoX-Fun

# 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. 필수 의존성

```txt
Pillow
einops
safetensors
timm
torch>=2.1.2
omegaconf
accelerate>=0.25.0
diffusers>=0.30.1
transformers>=4.46.2
```

---

## 디렉토리 구조

```
📦 VideoX-Fun/
├── 📂 models/
│   ├── 📂 Diffusion_Transformer/
│   │   └── 📂 Z-Image-Turbo/              # 베이스 모델 (총 32.9 GB)
│   │       ├── transformer/               # Transformer 모델
│   │       ├── vae/                       # VAE 모델
│   │       ├── tokenizer/                 # 토크나이저
│   │       ├── text_encoder/              # Text Encoder (Qwen3)
│   │       ├── scheduler/                 # 스케줄러
│   │       └── model_index.json
│   └── 📂 Personalized_Model/             # ControlNet 가중치 (각 6.71 GB)
│       ├── 📦 Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors    (6.71 GB)
│       ├── 📦 Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors           (6.71 GB)
│       └── 📦 Z-Image-Turbo-Fun-Controlnet-Tile-2.1-8steps.safetensors     (6.71 GB)
├── 📂 config/
│   └── 📂 z_image/
│       └── z_image_control_2.1.yaml
├── 📂 examples/
│   └── 📂 z_image_fun/
│       ├── predict_t2i_control_2.1.py      # ControlNet 생성
│       ├── predict_i2i_inpaint_2.1.py      # Inpainting
│       └── predict_i2i_tile_2.1.py         # Super Resolution
└── 📂 asset/                               # 샘플 이미지들
```

### 모델 구성요소 용량

> **참조**: 
> - [Z-Image-Turbo (베이스 모델)](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/main)
> - [Z-Image-Turbo-Fun-Controlnet-Union-2.1](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1/tree/main)

| 구성요소 | 디스크 용량 | 설명 |
|----------|-------------|------|
| **Z-Image-Turbo (베이스 모델 전체)** | **32.9 GB** | transformer + vae + text_encoder + tokenizer + scheduler |
| ├─ transformer/ | ~20 GB | DiT Transformer 모델 |
| ├─ text_encoder/ | ~12 GB | Qwen3 Text Encoder |
| ├─ vae/ | ~0.3 GB | VAE Encoder/Decoder |
| ├─ tokenizer/ | ~5 MB | 토크나이저 |
| └─ scheduler/ | ~2 KB | 스케줄러 설정 |
| **ControlNet 가중치 (각각)** | **6.71 GB** | ControlNet 추가 레이어 |
| **총 필요 디스크 용량** | **~40 GB** | 베이스 + ControlNet 1개 기준 |

### 모델 다운로드

```bash
# 디렉토리 생성
mkdir -p models/Diffusion_Transformer
mkdir -p models/Personalized_Model

# HuggingFace에서 다운로드 (CLI 또는 웹에서 직접 다운로드)
# 베이스 모델: Z-Image-Turbo
# ControlNet 가중치: Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors
```

---

## 지원 기능

### 제어 조건 (Control Conditions)
| 조건 | 설명 | 용도 |
|------|------|------|
| **Canny** | 엣지 검출 | 윤곽선 기반 생성 |
| **HED** | Holistically-nested Edge Detection | 부드러운 엣지 기반 생성 |
| **Depth** | 깊이 맵 | 3D 구조 유지 |
| **Pose** | 자세 추정 (DWPose 권장) | 인체 포즈 기반 생성 |
| **MLSD** | 직선 검출 | 건축물/구조물 생성 |

### 추가 기능
- **Inpainting**: 마스크 영역 재생성
- **Super Resolution**: Tile 모델로 고해상도 업스케일링

---

## 사용 예제

### 1. ControlNet 이미지 생성 (T2I Control)

```python
import os
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf

from videox_fun.dist import set_multi_gpus_devices
from videox_fun.models import (
    AutoencoderKL, AutoTokenizer,
    Qwen3ForCausalLM, ZImageControlTransformer2DModel
)
from videox_fun.pipeline import ZImageControlPipeline
from videox_fun.utils.utils import get_image_latent

# ==================== 설정 ====================
# GPU 메모리 모드
GPU_memory_mode = "model_cpu_offload"  # 권장

# 경로 설정
config_path = "config/z_image/z_image_control_2.1.yaml"
model_name = "models/Diffusion_Transformer/Z-Image-Turbo"
transformer_path = "models/Personalized_Model/Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors"

# 생성 파라미터
sample_size = [1728, 992]  # [height, width]
weight_dtype = torch.bfloat16  # V100/2080ti는 torch.float16 사용
control_image = "asset/pose.jpg"
control_context_scale = 0.75  # 권장 범위: 0.65 ~ 0.90
num_inference_steps = 8  # 8-step 모델 사용 시
guidance_scale = 0.00
seed = 43

prompt = "상세한 프롬프트를 입력하세요. 더 안정적인 결과를 위해 자세한 설명을 권장합니다."
negative_prompt = " "

# ==================== 모델 로드 ====================
device = set_multi_gpus_devices(ulysses_degree=1, ring_degree=1)
config = OmegaConf.load(config_path)

# Transformer 로드
transformer = ZImageControlTransformer2DModel.from_pretrained(
    model_name,
    subfolder="transformer",
    low_cpu_mem_usage=True,
    torch_dtype=weight_dtype,
    transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
).to(weight_dtype)

# ControlNet 가중치 로드
if transformer_path:
    from safetensors.torch import load_file
    state_dict = load_file(transformer_path)
    m, u = transformer.load_state_dict(state_dict, strict=False)
    print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

# VAE 로드
vae = AutoencoderKL.from_pretrained(model_name, subfolder="vae").to(weight_dtype)

# Tokenizer & Text Encoder 로드
tokenizer = AutoTokenizer.from_pretrained(model_name, subfolder="tokenizer")
text_encoder = Qwen3ForCausalLM.from_pretrained(
    model_name, subfolder="text_encoder",
    torch_dtype=weight_dtype, low_cpu_mem_usage=True
)

# Scheduler 로드
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_name, subfolder="scheduler")

# Pipeline 생성
pipeline = ZImageControlPipeline(
    vae=vae,
    tokenizer=tokenizer,
    text_encoder=text_encoder,
    transformer=transformer,
    scheduler=scheduler,
)

# GPU 메모리 모드 적용
if GPU_memory_mode == "model_cpu_offload":
    pipeline.enable_model_cpu_offload(device=device)
else:
    pipeline.to(device=device)

# ==================== 생성 ====================
generator = torch.Generator(device=device).manual_seed(seed)

with torch.no_grad():
    # Control 이미지 전처리
    control_img = get_image_latent(control_image, sample_size=sample_size)[:, :, 0]
    
    # Inpaint 이미지 없음 (순수 ControlNet 생성)
    inpaint_image = torch.zeros([1, 3, sample_size[0], sample_size[1]])
    mask_image = torch.ones([1, 1, sample_size[0], sample_size[1]]) * 255
    
    sample = pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=sample_size[0],
        width=sample_size[1],
        generator=generator,
        guidance_scale=guidance_scale,
        image=inpaint_image,
        mask_image=mask_image,
        control_image=control_img,
        num_inference_steps=num_inference_steps,
        control_context_scale=control_context_scale,
    ).images

# 저장
sample[0].save("output.png")
```

---

### 2. Inpainting + ControlNet

```python
# ... 위의 모델 로드 코드와 동일 ...

# Inpainting 설정
control_image = "asset/pose.jpg"      # Pose 제어 이미지
inpaint_image = "asset/8.png"         # 원본 이미지
mask_image = "asset/mask.png"         # 마스크 (흰색 = 재생성 영역)
control_context_scale = 0.75

with torch.no_grad():
    # 이미지 전처리
    control_img = get_image_latent(control_image, sample_size=sample_size)[:, :, 0]
    inpaint_img = get_image_latent(inpaint_image, sample_size=sample_size)[:, :, 0]
    mask_img = get_image_latent(mask_image, sample_size=sample_size)[:, :1, 0]
    
    sample = pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=sample_size[0],
        width=sample_size[1],
        generator=generator,
        guidance_scale=guidance_scale,
        image=inpaint_img,
        mask_image=mask_img,
        control_image=control_img,
        num_inference_steps=num_inference_steps,
        control_context_scale=control_context_scale,
    ).images

sample[0].save("inpainted_output.png")
```

---

### 3. Super Resolution (Tile)

> ⚠️ **Tile 모델 사용 시**: `inpaint_image`와 `mask_image`는 `None`으로 설정

```python
# Tile 모델 경로
transformer_path = "models/Personalized_Model/Z-Image-Turbo-Fun-Controlnet-Tile-2.1-8steps.safetensors"

# 저해상도 이미지
control_image = "asset/low_res.png"
control_context_scale = 0.85  # Tile 모델은 더 높은 값 권장

# ... 모델 로드 코드 동일 ...

with torch.no_grad():
    control_img = get_image_latent(control_image, sample_size=sample_size)[:, :, 0]
    
    # Tile 모델에서는 inpaint/mask 사용 안함
    inpaint_image = torch.zeros([1, 3, sample_size[0], sample_size[1]])
    mask_image = torch.ones([1, 1, sample_size[0], sample_size[1]]) * 255
    
    sample = pipeline(
        prompt=prompt,  # 이미지를 상세히 설명하는 프롬프트
        negative_prompt=negative_prompt,
        height=sample_size[0],
        width=sample_size[1],
        generator=generator,
        guidance_scale=0.00,
        image=inpaint_image,
        mask_image=mask_image,
        control_image=control_img,
        num_inference_steps=8,
        control_context_scale=control_context_scale,
    ).images

sample[0].save("high_res_output.png")
```

---

## 파라미터 상세 설명

### 핵심 파라미터

| 파라미터 | 타입 | 기본값 | 설명 |
|----------|------|--------|------|
| `prompt` | str | - | 생성할 이미지 설명. **자세할수록 안정적인 결과** |
| `negative_prompt` | str | " " | 제외할 요소 설명 |
| `height`, `width` | int | - | 출력 해상도. `sample_size = [height, width]` |
| `num_inference_steps` | int | 8 | 추론 스텝 수. **8-step 모델은 8 권장** |
| `control_context_scale` | float | 0.75 | **ControlNet 강도. 0.65~0.90 권장** |
| `guidance_scale` | float | 0.00 | CFG 스케일. 일반적으로 0 사용 |
| `seed` | int | - | 재현성을 위한 시드 값 |

### 이미지 입력

| 파라미터 | 설명 |
|----------|------|
| `control_image` | 제어 이미지 (Pose, Canny, Depth 등) |
| `image` (inpaint_image) | Inpainting용 원본 이미지 |
| `mask_image` | Inpainting 마스크 (흰색 = 재생성) |

### Config 파라미터 (`z_image_control_2.1.yaml`)

```yaml
format: diffusers
pipeline: z_image
transformer_additional_kwargs:
    control_layers_places: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
    control_refiner_layers_places: [0, 1]
    add_control_noise_refiner: true
    add_control_noise_refiner_correctly: true  # 2.1에서 수정된 옵션
    control_in_dim: 33
```

---

## 최적화 가이드

### GPU 메모리 모드

> **기준**: 베이스 모델(32.9GB) + ControlNet(6.71GB) = 총 ~40GB 디스크  
> **해상도**: 1728×992 기준, 더 높은 해상도는 추가 VRAM 필요

| 모드 | VRAM 사용량 | 속도 | 권장 GPU | 설명 |
|------|-------------|------|----------|------|
| `model_full_load` | **~42-48 GB** | 🟢 빠름 | A100 80GB, H100 | 전체 모델 GPU 로드 |
| `model_full_load_and_qfloat8` | **~24-28 GB** | 🟢 빠름 | RTX 4090, A100 40GB | FP8 양자화로 ~45% 절감 |
| `model_cpu_offload` | **~20-24 GB** (피크) | 🟡 중간 | RTX 3090/4090 | 사용 후 CPU로 오프로드 (**권장**) |
| `model_cpu_offload_and_qfloat8` | **~12-16 GB** (피크) | 🟡 중간 | RTX 3080/4080 | FP8 + CPU 오프로드 |
| `sequential_cpu_offload` | **~8-12 GB** | 🔴 느림 | RTX 3060/4060 | 레이어별 CPU 오프로드 |

#### VRAM 사용량 상세 분석

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    모델 구성요소별 VRAM 사용량 (bfloat16)                 │
├─────────────────────────────────────────────────────────────────────────┤
│  Transformer (DiT)      : ~20 GB                                        │
│  Text Encoder (Qwen3)   : ~12 GB                                        │
│  ControlNet 가중치       : ~6.7 GB                                       │
│  VAE                    : ~0.3 GB                                       │
│  ──────────────────────────────────                                     │
│  합계 (full load)       : ~39-40 GB                                     │
│  + 추론 시 중간 텐서     : ~3-8 GB (해상도에 따라 변동)                   │
├─────────────────────────────────────────────────────────────────────────┤
│  FP8 양자화 적용 시      : Transformer ~10 GB, ControlNet ~3.4 GB       │
│  → FP8 full load        : ~24-28 GB                                     │
└─────────────────────────────────────────────────────────────────────────┘
```

#### 해상도별 추가 VRAM 요구량

| 해상도 | 추가 VRAM (중간 텐서) | 총 예상 VRAM (model_cpu_offload) |
|--------|----------------------|----------------------------------|
| 512×512 | ~1-2 GB | ~18-20 GB |
| 1024×1024 | ~2-4 GB | ~20-24 GB |
| 1728×992 (기본) | ~3-5 GB | ~22-26 GB |
| 2048×2048 (Tile) | ~6-10 GB | ~28-34 GB |

#### GPU별 권장 설정

| GPU | VRAM | 권장 모드 | 권장 해상도 |
|-----|------|-----------|-------------|
| RTX 4090 | 24 GB | `model_cpu_offload` | 1728×992 이하 |
| RTX 3090 | 24 GB | `model_cpu_offload` | 1024×1024 이하 |
| RTX 4080 | 16 GB | `model_cpu_offload_and_qfloat8` | 1024×1024 이하 |
| RTX 3080 | 10-12 GB | `sequential_cpu_offload` | 768×768 이하 |
| RTX 4060/3060 | 8 GB | `sequential_cpu_offload` | 512×512 |
| A100 40GB | 40 GB | `model_full_load_and_qfloat8` | 2048×2048 |
| A100 80GB / H100 | 80 GB | `model_full_load` | 2048×2048+ |

### 적용 방법

```python
GPU_memory_mode = "model_cpu_offload"  # 선택

if GPU_memory_mode == "sequential_cpu_offload":
    pipeline.enable_sequential_cpu_offload(device=device)
elif GPU_memory_mode == "model_cpu_offload_and_qfloat8":
    from videox_fun.utils.fp8_optimization import convert_model_weight_to_float8, convert_weight_dtype_wrapper
    convert_model_weight_to_float8(transformer, exclude_module_name=["img_in", "txt_in", "timestep"], device=device)
    convert_weight_dtype_wrapper(transformer, weight_dtype)
    pipeline.enable_model_cpu_offload(device=device)
elif GPU_memory_mode == "model_cpu_offload":
    pipeline.enable_model_cpu_offload(device=device)
elif GPU_memory_mode == "model_full_load_and_qfloat8":
    convert_model_weight_to_float8(transformer, exclude_module_name=["img_in", "txt_in", "timestep"], device=device)
    convert_weight_dtype_wrapper(transformer, weight_dtype)
    pipeline.to(device=device)
else:
    pipeline.to(device=device)
```

### 메모리 최적화 팁

1. **낮은 VRAM에서 실행 시**:
   - `sequential_cpu_offload` + 낮은 해상도 사용
   - 충분한 시스템 RAM 필요 (최소 64GB 권장)
   
2. **속도 vs 메모리 균형**:
   - `model_cpu_offload`가 속도와 메모리의 최적 균형점
   - FP8 양자화는 품질 손실 최소화하면서 ~45% 메모리 절감

3. **시스템 요구사항**:
   ```
   최소: 16GB VRAM + 32GB RAM
   권장: 24GB VRAM + 64GB RAM
   최적: 48GB+ VRAM 또는 Multi-GPU
   ```

### FP8 양자화

```python
from videox_fun.utils.fp8_optimization import convert_model_weight_to_float8, convert_weight_dtype_wrapper

# FP8 변환 (특정 레이어 제외)
convert_model_weight_to_float8(
    transformer,
    exclude_module_name=["img_in", "txt_in", "timestep"],
    device=device
)
convert_weight_dtype_wrapper(transformer, weight_dtype)
```

> ⚠️ FP8은 GPU에서만 동작합니다. CPU 오프로드와 함께 사용 가능.

### torch.compile (속도 향상)

```python
compile_dit = True

if compile_dit:
    for i in range(len(pipeline.transformer.transformer_blocks)):
        pipeline.transformer.transformer_blocks[i] = torch.compile(
            pipeline.transformer.transformer_blocks[i]
        )
    print("Compile enabled")
```

> ⚠️ `compile_dit`는 `fsdp_dit` 및 `sequential_cpu_offload`와 호환되지 않습니다.

### Multi-GPU 설정

```python
from videox_fun.dist import set_multi_gpus_devices, shard_model
from functools import partial

# 8 GPU 예시: ulysses_degree × ring_degree = GPU 수
ulysses_degree = 2
ring_degree = 4

device = set_multi_gpus_devices(ulysses_degree, ring_degree)

# Multi-GPU 활성화
if ulysses_degree > 1 or ring_degree > 1:
    transformer.enable_multi_gpus_inference()
    
    # FSDP 사용 시
    fsdp_dit = True
    if fsdp_dit:
        shard_fn = partial(shard_model, device_id=device, param_dtype=weight_dtype, 
                          module_to_wrapper=list(transformer.layers))
        pipeline.transformer = shard_fn(pipeline.transformer)
```

### Weight Dtype

```python
# 최신 GPU (A100, RTX 3090+)
weight_dtype = torch.bfloat16

# 구형 GPU (V100, RTX 2080 Ti)
weight_dtype = torch.float16
```

---

## Control Scale & Steps 가이드

### 8-step 모델 (`*-8steps.safetensors`)

| 상황 | control_context_scale | num_inference_steps |
|------|----------------------|---------------------|
| 표준 사용 | 0.75 | **8** |
| 강한 제어 | 0.85 ~ 0.90 | **8** |
| Super Resolution | 0.85 | **8** |

### 일반 2.1 모델 (`*-2.1.safetensors`)

| control_context_scale | 권장 Steps | 결과 |
|-----------------------|------------|------|
| 0.65 | 9-10 | 부드러운 제어 |
| 0.70 | 10-20 | 균형잡힌 결과 |
| 0.75 | 20-30 | 안정적인 제어 |
| 0.80 | 30-40 | 강한 제어 |
| 0.90+ | 40+ | 매우 강한 제어 |

> 💡 **핵심**: control_context_scale이 높아질수록 더 많은 스텝이 필요합니다.

---

## 주의사항

### 버전 2.0 → 2.1 변경사항

1. **typo 수정**: 2.0에서 `control_layers`가 `control_noise_refiner` 대신 잘못 사용됨
2. **속도 개선**: 2.1에서 forward pass 중복 제거로 속도 정상화
3. **config 변경**: `add_control_noise_refiner_correctly: true` 추가

### 알려진 문제

- ControlNet 적용 시 Z-Image-Turbo의 가속 기능이 일부 손실됨
- 8-step 증류 모델이 아닌 경우 블러리한 결과 가능성
- **해결책**: `*-8steps.safetensors` 모델 사용 권장

### 프롬프트 권장사항

```python
# ✅ 좋은 예시 - 상세한 설명
prompt = """화면 중앙에 젊은 여성이 서 있습니다. 밝은 보라색 긴 머리카락이 바람에 흩날리며, 
검은색 리본 머리 장식을 하고 있습니다. 흰색 민소매 원피스를 입고 있으며, 
배경은 맑은 하늘과 푸른 바다입니다..."""

# ❌ 나쁜 예시 - 너무 짧음
prompt = "보라색 머리 소녀"
```

### Negative Prompt 예시

```python
# 안정성 향상을 위한 negative prompt
negative_prompt = "模糊，突变，变形，失真，画面暗，文本字幕，画面固定，连环画，漫画，线稿，没有主体。"
# 또는
negative_prompt = "blurry, mutation, deformed, distorted, dark, text, subtitles, comic, manga, line art, no subject"
```

---

## 빠른 시작 체크리스트

- [ ] `models/Diffusion_Transformer/Z-Image-Turbo` 다운로드
- [ ] `models/Personalized_Model/Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors` 다운로드
- [ ] `config/z_image/z_image_control_2.1.yaml` 확인
- [ ] GPU 메모리에 맞는 `GPU_memory_mode` 선택
- [ ] `control_context_scale = 0.75`, `num_inference_steps = 8` 설정
- [ ] 상세한 프롬프트 작성
- [ ] 실행: `python examples/z_image_fun/predict_t2i_control_2.1.py`

---

## 예제 파일 위치

| 기능 | 파일 경로 |
|------|----------|
| ControlNet 생성 | `examples/z_image_fun/predict_t2i_control_2.1.py` |
| Inpainting | `examples/z_image_fun/predict_i2i_inpaint_2.1.py` |
| Super Resolution | `examples/z_image_fun/predict_i2i_tile_2.1.py` |

---

## 참고 자료

- [GitHub Repository](https://github.com/aigc-apps/VideoX-Fun)
- [Hugging Face Model Card](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1)
- [DWPose (Pose 추출 도구)](https://github.com/IDEA-Research/DWPose)

