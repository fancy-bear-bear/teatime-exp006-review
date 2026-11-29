这是 `teatime` **EXP-006 自训复现**的结果目录。两份 JSON 给出具体跑分，两张图用来解释差距，还有一份文件记录代码版本。

|文件|里面是什么|
|---|---|
|`metrics.json`|**我们自训模型的评测明细**。共 59 条查询，整体 **61.61% mIoU、88.14% 定位准确率**，也能查每条查询的帧号、IoU 和选中的层级。[本地数据](E:/langsplat-data/official/trained/teatime-eval-original/metrics.json)|
|`author-control-metrics.json`|**作者公开权重在我们本地的复评结果**。用同一套规则评测，同为 59 条查询，得到 **64.98% mIoU、88.14% 定位准确率**。论文报告的 mIoU 是 **65.10%**。[本地对照数据](E:/langsplat-data/official/author-control/teatime-recheck-20261117/metrics.json)|
|`per-view-comparison.png`|**按视角比较的柱状图**。把每帧的查询 IoU 取平均，蓝色是作者模型，橙色是自训模型。第 107 帧平均差距最大，第 25 帧自训反而略高。[柱状图](C:/Users/Administrator/Documents/ChatGPT/3D/VACA研究/09-资料/附件/EXP006-teatime-per-view-comparison.png)|
|`apple-error-comparison.png`|**刚才那张苹果错例图**。第 129 帧里，作者模型的苹果 IoU 是 **95.38%**，自训模型多圈了背景，只有 **45.22%**。[错例图](C:/Users/Administrator/Documents/ChatGPT/3D/VACA研究/09-资料/附件/EXP006-teatime-apple-error.png)|
|`source-revisions.json`|**代码版本记录**，用来追溯这次结果对应哪版源码。|
