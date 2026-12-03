# 核心参考文献与项目对应关系

以下优先列出同行评审会议/期刊论文及出版方页面。文献提供方法依据，不代表这些方法已在本项目数据上验证有效。

## 多径雷达鬼影建模与检测

1. **Zheng, L. et al. (2024). “Detection of Ghost Targets for Automotive Radar in the Presence of Multipath.” IEEE Transactions on Signal Processing, 72, 2204–2220.**
   - DOI: https://doi.org/10.1109/TSP.2024.3384750
   - IEEE 页面: https://ieeexplore.ieee.org/document/10488858
   - 价值：从直接路径与间接路径的 DOD/DOA 关系构造复合假设检验，讨论多径导致角度估计偏差/鬼影的检测。适合用于完善物理解释、异常类型与传统算法诊断特征。

2. **“Multipath Ghost Target Identification for Automotive MIMO Radar.” IEEE VTC2022-Fall.**
   - DOI: https://doi.org/10.1109/VTC2022-Fall57202.2022.10012904
   - IEEE 页面: https://ieeexplore.ieee.org/document/10012904
   - 价值：建立水平 MIMO 阵列多径模型，区分 DOA≠DOD 与 DOA=DOD 的路径类型，并利用角度估计及几何关系识别鬼影。适合对照本项目路径几何与多站点关联规则。

## 多任务损失权重与梯度冲突

3. **Chen, Z. et al. (2018). “GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks.” ICML, PMLR 80:794–803.**
   - 论文主页/PDF: https://proceedings.mlr.press/v80/chen18a.html
   - 价值：基于共享层梯度范数与相对训练速率调整任务权重。若本项目梯度审计确认任务训练速率失衡，可作为比纯验证指标调权更有理论依据的后续候选。

4. **Kendall, A., Gal, Y., & Cipolla, R. (2018). “Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics.” CVPR, 7482–7491.**
   - CVF 官方论文页: https://openaccess.thecvf.com/content_cvpr_2018/html/Kendall_Multi-Task_Learning_Using_CVPR_2018_paper.html
   - DOI: https://doi.org/10.1109/CVPR.2018.00781
   - 价值：通过任务同方差不确定性学习多任务损失权重。可作为分类、位置、速度量纲不同情况下的备选，但要注意不确定性权重可能降低困难任务的权重，必须保留定位保护指标。

5. **Sener, O. & Koltun, V. (2018). “Multi-Task Learning as Multi-Objective Optimization.” NeurIPS 31.**
   - NeurIPS 官方论文页: https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html
   - 价值：将多任务学习视为多目标优化，强调加权和可能无法解决任务冲突。适合在梯度余弦相似度分析确认冲突后，研究 Pareto/MGDA 类方法。

## 多目标跟踪评价（可选扩展）

6. **Luiten, J. et al. (2021). “HOTA: A Higher Order Metric for Evaluating Multi-object Tracking.” International Journal of Computer Vision, 129, 548–578.**
   - DOI: https://doi.org/10.1007/s11263-020-01375-2
   - Springer 官方开放论文页: https://link.springer.com/article/10.1007/s11263-020-01375-2
   - 价值：联合考虑检测、关联和定位的跟踪评价。当前项目已要求 RMSE、Recall/F1、IoU；若后续论文重点扩展到多目标轨迹身份保持，可补充 HOTA/DetA/AssA，而不应替代当前主指标。

## 阅读顺序建议

- 第一优先：Zheng et al. 2024（多径鬼影物理与检测）。
- 第二优先：Chen et al. 2018、Kendall et al. 2018（损失权重方法的适用条件与差异）。
- 第三优先：Sener & Koltun 2018（确认梯度冲突后再读）。
- 跟踪评价扩展：Luiten et al. 2021。
