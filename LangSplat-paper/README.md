# LangSplat 源码导览 · TeaTime EXP-006

这里保存了 TeaTime 全自训复现所用的 LangSplat 源码快照。实验使用 LERF 的 177 张照片及配套相机、初始点云和标注，在本地生成 SAM/CLIP 特征、训练 RGB 高斯、训练 3 维 AE，再训练三层语言场。

[LangSplat 上游仓库](https://github.com/minghanqin/LangSplat) · [CVPR 2024 论文](https://arxiv.org/abs/2312.16084) · [代码许可](LICENSE.md) · [实验首页](../README.md)

## 训练主线

**照片和相机 → SAM/CLIP 二维特征 → 3 维 AE 编码 → 三层语言场 → 渲染 → 文本查询评测。** RGB 高斯从同一份场景数据单独训练，随后作为语言场的初始化。

| 阶段 | 从哪个文件看 | 输入和输出 |
| --- | --- | --- |
| 读取场景 | [scene/dataset_readers.py](scene/dataset_readers.py)、[scene/cameras.py](scene/cameras.py) | 读取照片、相机和初始点云，构造训练视角。若从原始照片开始做 COLMAP，可看 [convert.py](convert.py)。本次复现直接使用公开数据配套的 COLMAP 结果。 |
| 生成二维特征 | [preprocess_teatime_original.py](preprocess_teatime_original.py) → [preprocess.py](preprocess.py) | 对每张图生成 SAM 掩码，再提取区域级 512 维 CLIP 特征。`_s.npy` 记录像素对应哪个区域，`_f.npy` 保存区域特征。 |
| 训练 RGB 高斯 | [reproduce_official.py](reproduce_official.py) → [train.py](train.py) | 读取照片、相机和点云，优化 RGB 高斯并保存 30k 检查点。 |
| 训练并应用 AE | [run_autoencoder_original.py](run_autoencoder_original.py) → [autoencoder/train.py](autoencoder/train.py)、[autoencoder/test.py](autoencoder/test.py) | 先训练 100 轮，再把每张图的 512 维区域特征编码成 3 维。编码结果与原掩码配套提供语言监督。 |
| 训练三层语言场 | [train.py](train.py)、[scene/gaussian_model.py](scene/gaussian_model.py) | 从同一份 RGB 30k 权重初始化，三个 SAM 掩码层分开训练，每层各 30k 步。固定高斯几何、颜色和透明度，用 L1 损失更新高斯的语言特征。 |
| 渲染并评测 | [render_official_control.py](render_official_control.py) → [eval/evaluate_streamed.py](eval/evaluate_streamed.py) → [eval/evaluate_iou_loc.py](eval/evaluate_iou_loc.py) | 对标注视角渲染三层特征，用配套 AE 解码并计算文字相关性，最终输出逐查询 IoU、mIoU 和定位准确率。 |

[run_teatime_original_pipeline.ps1](run_teatime_original_pipeline.ps1) 是本轮的 PowerShell 串行入口。它等待预处理完成，检查数据，读取已有 RGB 30k 权重，再依次运行 AE、三层语言场、渲染和评测。脚本使用实验机器上的路径。安装依赖和复现配置见 [environment.yml](environment.yml) 与 [ORIGINAL-CONFIG.md](ORIGINAL-CONFIG.md)。

## 核心目录

| 目录 | 主要内容 |
| --- | --- |
| [arguments/](arguments/) | 模型、训练和渲染参数的定义与默认值。 |
| [scene/](scene/) | 场景和相机读取、高斯参数、优化器与检查点管理。 |
| [autoencoder/](autoencoder/) | AE 结构、数据读取、训练与整场编码。 |
| [gaussian_renderer/](gaussian_renderer/) | Python 渲染入口，调用下层 CUDA 光栅化。 |
| [submodules/](submodules/) | LangSplat 使用的 SAM、CUDA 高斯光栅化及近邻计算源码，固定版本见[源码清单](../results/source-revisions.json)。 |
| [eval/](eval/) | 文本相关性、分割和定位评测，以及诊断脚本。 |
| [utils/](utils/) · [lpipsPyTorch/](lpipsPyTorch/) | 相机、图像与损失等公共函数，以及图像感知相似度 LPIPS 的实现。 |

## 辅助脚本与检查

| 文件 | 用途 |
| --- | --- |
| [validate_teatime_features.py](validate_teatime_features.py) | 检查 177 张图的掩码及特征文件是否齐全，维度与索引是否对应。 |
| [verify_language_geometry.py](verify_language_geometry.py) | 检查三层权重是否保留 RGB 初始化的高斯参数，以及是否只训练语言向量。 |
| [exact_mask_nms.py](exact_mask_nms.py) · [static_feature_cache.py](static_feature_cache.py) | 分别加速掩码去重和语言监督读取。对应测试检查原输入下结果是否一致。 |
| [audit_author_chain.py](audit_author_chain.py) · [download_author_reference.py](download_author_reference.py) | 准备并核验作者公开模型的本地对照。 |
| [monitor_paper_run.py](monitor_paper_run.py) · [build-official-fixed.cmd](build-official-fixed.cmd) | 分别读取训练进度、在本地 Windows 环境编译 CUDA 扩展。 |
| [process.sh](process.sh) · [run_paper_pipeline.ps1](run_paper_pipeline.ps1) | 分别是 Bash 流程示例、包含作者对照和 Sofa 实验的另一条运行流程。 |

## 对照与结果

EXP-006 使用 **3 维 AE、每个语言层 30,000 步**。评测覆盖 **59 个查询–视角对**，采用公开 LERF 实现的 **0.40 分割阈值、30 像素均值滤波和峰值选层**。详见[评测口径记录](EVALUATION-PROVENANCE.md)。

- 自训模型的总分和逐查询结果。[自训评测](../results/metrics.json)
- 作者公开权重在本地同规则下的复评。[作者复评](../results/author-control-metrics.json)
- 按视角的平均 IoU 和第 129 帧苹果的误检可视化。[分视角对比](../results/per-view-comparison.png) · [苹果错例](../results/apple-error-comparison.png)
