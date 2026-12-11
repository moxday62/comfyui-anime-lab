# 本地模型目录与按需下载清单

> 原则：**主模型不反复换；LoRA、抠图模型、控制模型按需求下载；用不到的先删，需要时按本目录取回。**
> 这份目录只记录模型用途、占用、兼容性和保留建议，不把第三方权重、立绘、背景或音频随仓库打包分发。

## 1. 本机盘点口径

- ComfyUI 模型根目录：`D:\ComfyUI\ComfyUI_windows_portable\ComfyUI\models`
- rembg 本地缓存目录：`C:\Users\21165\.rembg\models`
- 盘点时间：2026-12-11（本机 RTX 4050 Laptop GPU，显存约 6 GB，内存 16 GB）
- 单位：MB；空目录和占位文件不计入有效占用。

## 2. 按目录占用汇总

| 目录 | 有效文件 | 占用 MB | 主要用途 | 当前保留建议 |
| --- | ---: | ---: | --- | --- |
| `checkpoints` | 5 | 27400.63 | SDXL/Illustrious、Meina、LTXV 主底模 | 保留 1 套常用 SDXL；其余按需求下载 |
| `unet` | 3 | 22938.26 | FLUX FP8/GGUF、NOVA 3DCG UNet | 不做 FLUX/3DCG 时优先清理 |
| `diffusers` | 1 | 40 | 4897.26 | NOVA 3DCG diffusers 整包 | 不做 3DCG 手办质感时可删 |
| `vae` | 5 | 4935.50 | FLUX AE、SDXL VAE、LTXV VAE、Anything VAE | 保留当前主底模对应 VAE；重复 VAE 可删 |
| `text_encoders` | 2 | 4901.96 | FLUX T5XXL、CLIP-L | 仅 FLUX 工作流需要；清理 FLUX 时可一起删 |
| `controlnet` | 2 | 4772.45 | SDXL OpenPose、Scribble 姿势/线稿控制 | 只在固定姿势或线稿参考时保留 |
| `animatediff_models` | 2 | 2501.88 | SD1.5 / SDXL AnimateDiff 运动模型 | 暂不做动画时可删 |
| `clip_vision` | 1 | 2411.24 | IP-Adapter 视觉编码 | 多图参考/角色一致性工作流需要 |
| `ipadapter` | 2 | 1336.08 | SDXL IP-Adapter 权重 | 与 `clip_vision` 配套使用 |
| `background_removal` | 1 | 423.88 | ComfyUI 原生背景移除模型 BiRefNet | 抠图主途径，当前保留 |
| `loras` | 1 | 128.39 | SD1.5 LCM 加速 LoRA | 不是角色/服装 LoRA；不需要加速采样可删 |
| `upscale_models` | 1 | 63.86 | 4x NMKD 放大模型 | 出图后超分时保留；仅做立绘抠图可删 |
| `vae_approx` | 6 | 14.05 | 轻量预览 VAE | 占用很小，可保留 |

### 2.1 rembg 缓存占用

| 模型 | 占用 MB | 用途 | 保留建议 |
| --- | ---: | --- | --- |
| `u2net.onnx` | 167.84 | rembg 通用主体分割 | 本地抠图备选；暂不用 rembg 可删，首次使用会重新下载 |
| `isnet-anime.onnx` | 167.91 | rembg 动漫向主体分割 | 动漫素材备选；若只用 ComfyUI BiRefNet，可先删 |

## 3. 主底模与 LoRA 选型规则

### 3.1 主底模

- 日常 Galgame 立绘优先固定一套 **SDXL/Illustrious** 系底模，避免频繁切换导致角色风格漂移。
- FLUX、LTXV、NOVA 3DCG、AnimateDiff 属于专项工作流；没有对应任务时不长期留在本地。
- 删除大模型前先确认当前 ComfyUI 工作流不引用对应 checkpoint / UNet / VAE / encoder。

### 3.2 LoRA

当前本地只有：

- `lcm-lora-sdv1-5.safetensors`：SD1.5 加速采样 LoRA，**不是角色外观、服装、画风或表情 LoRA**。

后续按需求再下载，优先选择与现有 SDXL/Illustrious 底模兼容的版本：

| 需求方向 | 选择优先级 | 注意事项 |
| --- | --- | --- |
| 角色外观固定 | 角色特征 LoRA | 需核对训练底模和触发词；不要把 SD1.5 LoRA 直接套到 SDXL |
| 服装差分 | 服装/制服 LoRA | 服饰华丽程度以参考图为准，不擅自堆砌装饰 |
| 画风统一 | 画风 LoRA | 与主底模匹配，避免多 LoRA 权重互相打架 |
| 五官/手部补强 | 细节补强 LoRA | 小权重起步，先测单张再批量 |
| 表情差分 | 表情/情绪 LoRA | 与角色 LoRA 分开管理，便于回退 |

## 4. 建议的本地保留组合

### 4.1 最小立绘/抠图组合

保留：

- 1 套常用 SDXL/Illustrious checkpoint；
- 对应 SDXL VAE；
- `birefnet.safetensors`；
- 如做超分，保留 4x NMKD 放大模型；
- 如做多图参考，保留 IP-Adapter + CLIP Vision。

可先移除：

- 不使用的 FLUX FP8/GGUF、T5XXL、CLIP-L；
- 不使用的 LTXV、Meina、NOVA 3DCG diffusers 整包；
- 不使用的 AnimateDiff、ControlNet OpenPose/Scribble；
- rembg 缓存中当前不用的 ONNX 模型。

### 4.2 清理顺序

1. 先关闭 ComfyUI；
2. 记录当前工作流引用的模型文件名；
3. 删除确认不用的大模型目录文件；
4. 启动 ComfyUI 跑一次空工作流或已有工作流，检查缺模型提示；
5. 再清理 rembg 缓存；
6. 需要时按本目录重新下载对应模型。

## 5. 下载与取回边界

- 本仓库不托管模型权重；链接只用于指向原始模型页面或官方镜像。
- 模型许可证、商用限制、署名要求以原始发布页为准。
- 内部测试可用的素材不要对外打包、二次售卖或随工具库外流。
- 后续新增 LoRA 或抠图模型时，应先补充：用途、底模兼容性、大小、许可证、触发词/参数建议，再决定是否长期保留。
