# 视频分割与追踪机制对照

已下载并阅读五篇论文中与标签分配、传播、遮挡及训练扰动有关的章节，以及下列官方源文件。仓库 commit、文件 blob SHA 和论文编号见根目录 `REFERENCES.json`。本地 `references/` 保存研究副本和 PDF，GitHub 发布仅包含来源索引与本报告，不把这些外部项目作为新的可执行依赖。

| 方法与论文 | 官方代码机制 | 本任务借鉴及区别 |
|---|---|---|
| [GenVIS](https://arxiv.org/abs/2211.08834)，§3.2 UVLA | [matcher](https://github.com/miranheo/GenVIS/blob/58db73c184b977a55cf19b19f50a1b496132bdc0/genvis/modeling/genvis_matcher.py)：新目标 cost，排除已占用 query；[criterion](https://github.com/miranheo/GenVIS/blob/58db73c184b977a55cf19b19f50a1b496132bdc0/genvis/modeling/genvis_criterion.py) 合并历史与新匹配，旧绑定不换目标 | 借鉴不可任意切换的身份标签。我们的绑定仅在 Loss 内，运行 ID 仍来自预测。历史状态失效时允许发现 Query 恢复，不照搬“曾出现即永远禁止重分配”的闭集规则 |
| [MOTR](https://arxiv.org/abs/2105.03247)，§3.3 TALA | [motr.py](https://github.com/megvii-research/MOTR/blob/8690da3392159635ca37c31975126acf40220724/models/motr.py) `match_for_single_frame` 先按 obj_ids 继承 track 标签，再给 newborn detect queries 匹配未覆盖 GT；[qim.py](https://github.com/megvii-research/MOTR/blob/8690da3392159635ca37c31975126acf40220724/models/qim.py) 随机丢 track、注入 FP、更新 embedding | 借鉴 track/discovery 职责和唯一物体监督。我们保留 2 帧训练，不声称复现其长序列聚合与增强；无当前可见监督时保留三维场景状态，不照搬二维终止轨迹删除 |
| [TrackFormer](https://arxiv.org/abs/2101.02702)，训练分配与 query 增强 | [detr.py](https://github.com/timmeinhardt/trackformer/blob/e468bf156b029869f6de1be358bc11cd1f517f3c/src/trackformer/models/detr.py) 拼接 track embeddings；[matcher.py](https://github.com/timmeinhardt/trackformer/blob/e468bf156b029869f6de1be358bc11cd1f517f3c/src/trackformer/models/matcher.py) 固定历史 track 的对应目标、禁止 FP track 匹配其他 GT；训练含 FN/FP 扰动 | 借鉴固定身份与恢复候选。本文历史可见性与物体存在性分开；未知/不可见历史不直接监督背景。运行仍采用 Explicit ID，未复制其 box matcher 或 re-identification 规则 |
| [DVIS](https://arxiv.org/abs/2306.03413)，解耦 segmenter/tracker/refiner | [video_dvis_modules.py](https://github.com/zhang-tao-whu/DVIS/blob/6695214bbdda73a004c88c3ab697ce1d9356c3f4/dvis/video_dvis_modules.py) 当前 segmenter embedding 与上一帧输出构造 referring tracker，`match_embds` 用 cosine + Hungarian 预对齐 | P1b 借鉴观测与持久状态解耦；当前 A2 观测仍多对一，但唯一持久层负责最终读出。明确不用其 Hungarian 对齐，改用预测 word、NEW gate、当前 Mask 相容性与竞争 |
| [DVIS++](https://arxiv.org/abs/2312.13305)，denoising | [tracker.py](https://github.com/zhang-tao-whu/DVIS_Plus/blob/c0eb2495d595937538139dab6081dc790c0a6fe3/DVIS_Plus/dvis_Plus/tracker.py) 接入 Noiser；[noiser.py](https://github.com/zhang-tao-whu/DVIS_Plus/blob/c0eb2495d595937538139dab6081dc790c0a6fe3/DVIS_Plus/dvis_Plus/noiser.py) 提供 rs/wa/cc 等混淆方式，论文还含对比学习与 temporal refiner | 本轮只采用各 paired arm 一致的轻量历史 decoder 输入 dropout/噪声，检验缺失与不准状态的恢复；没有增加对比 Loss、离线未来帧 refiner 或额外训练序列预算 |

这些工作的训练 Hungarian、推理预对齐及身份继承并不是同一个机制。这里明确区分“借鉴标签约束”与“复制运行算法”。本实现没有声称 Persistent Query 是创新；P2 是否有额外收益必须由配对 P1、关闭先验和空间对应打乱三者共同判断。

## 本轮没有照搬的细节

- 不把二维暂离视野等同三维场景中物体消失，不根据 no-object 预测删除所有历史状态。
- 不引入未来帧 refinement，不让 GT 相机、Mask 或 ID 进入正式关联。
- 不用 GT 身份决定哪些预测状态参与投影、哪个观测写哪个状态；GT 仅定义事后 Loss 的目标。
- 轻量扰动不是 DVIS++ 完整 denoising 配方；未通过 GPU 和长序列评测前，不声称已获得同样鲁棒性。
