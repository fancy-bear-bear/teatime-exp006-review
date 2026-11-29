# TeaTime EXP-006

LangSplat LERF TeaTime 全自训实验，AE 为 3 维，三个语言层各训练 30,000 步。177 张训练图，评测覆盖 59 组视角与查询。

| 模型 | mIoU | 定位准确率 |
| --- | ---: | ---: |
| 全自训 | 61.61% | 88.14%（52/59） |
| 作者公开模型复评 | 64.98% | 88.14%（52/59） |

[正式逐查询结果](results/metrics.json) · [分视角对比](results/per-view-comparison.png) · [苹果误检示例](results/apple-error-comparison.png)

评测使用公开 LERF 代码，阈值 0.40、30 像素平滑、相关性峰值选层。全自训包含本地 RGB、SAM/CLIP 预处理、AE 和三个语言层。照片、相机参数、初始点云和标注来自公开数据。

源码取自 `teatime-full-2026-11-18`（`2e91cc37c7282adc30c8068b9427d2ebd04915bd`）。子模块固定版本见[源码清单](results/source-revisions.json)。入口见[预处理脚本](LangSplat-paper/preprocess_teatime_original.py)和[训练与评测脚本](LangSplat-paper/run_teatime_original_pipeline.ps1)。
