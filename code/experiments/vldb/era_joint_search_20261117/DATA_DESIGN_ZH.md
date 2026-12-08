# 联合 E/R/A 实验：数据与消费者设计（2026-11-17）

本文件记录新数据的预先选择理由、实现口径和适用边界。小实验只检查数据接口、有效编码及 TRAIN/VAL 上的可行性；不根据其正负结果增删正式数据、变更标签、丢弃患者或选择更有利消费者。正式搜索域与推断规则以新实验协议为准。

## 1. 与现有 Figure 1 的联系

只读核对本地论文快照 `papers/VLDB/2026_vldb_artifact_20261101/verified_source/sections/introduction.tex`：Figure 1 是构造反例，E=0.025、R=0.99、A=0.05、lag=1..16。弱信号符号翻转可满足 E/A 而违反 R；整体偏移可满足 R/A 而违反 E；共享的强首样本可维持整体 R，却掩盖尾部周期 8→4，造成 A 失真。图中的 A 是分别中心化的重叠滞后切片 Pearson 差，不能解释为全频谱或跨通道相关保证。

新实验分别设置形状任务、被强瞬变掩盖的弱周期任务，以及只依赖均值的 IID 阴性任务。合成实验明确是机制验证，不冒充自然数据或普遍任务收益。真实数据不因 pilot 中未出现优势而剔除。

本轮按 VAL 任务指标联合选择 E/R/A，研究的是“任务已知条件下的配置能力”。原论文任务无关入库的定位并不由此自动获得验证，报告应明确这一边界。

## 2. 新真实 R 任务：MIT-BIH

官方数据库包含 48 段约半小时的双通道记录，来自 47 名受试者，采样率 360Hz，并有专家复核的心搏标注。201/202 来自同一受试者。官方说明了导联差异；主实验固定选择 MLII，114 使用对应的第二通道。排除四个起搏记录 102/104/107/217，研究对象限定为预先定义的非起搏心搏类别，而不是全部临床心律失常。[官方数据与使用说明](https://physionet.org/content/mitdb/1.0.0/)、[官方目录说明](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm)。

- 只下载全部记录的公开 header/roster 后形成患者分组；201/202 始终同组。seed=20261117 的固定排列划分为 24 TRAIN、8 VAL、11 TEST 患者。分组文件在读取新 TRAIN/VAL 波形前写入。
- 固定类别映射：N={N,L,R,e,j}，S={A,a,J,S}，V={V,E}，F={F}。其他注释不作为这四类任务的心搏样本；边界不能完整截取的心搏按预定规则排除。
- 每个心搏截取标注位置前 96、后 160 个采样点，共 256 点。只用标注位置做统一分段，不以压缩结果重新定位。
- 按患者的时间顺序，从所有合格心搏中用 `linspace` 均匀取样；TRAIN/TEST 每患者最多 64，VAL 每患者最多 16。这是冻结前的计算预算，不按类别或任务质量择优。
- 存储输入为物理 mV 的 float32，保留幅值差异；不逐窗标准化。固定的形状消费者在其内部做中心化/单位范数处理。
- 固定完整 Raw TRAIN 字典。每个压缩 VAL/TEST 窗口作为查询，计算类别 mAP@10（主）及 1NN balanced accuracy（辅助）。同源 TRAIN 自查询时排除自身，稳定排序处理距离并列。
- 每患者内部先对实际出现的类别取宏平均，再对患者取宏平均。保存每位患者 utility，统计重采样单位为患者；不能冒充患者独立的逐心搏置信区间。
- 这不是患病率研究，Raw 的跨患者形状识别能力也不保证很高。Raw 弱消费者、各类别稀缺性、全部无收益结果必须保留。

旧 ECG200 已在本项目多轮实验使用过，因此未被标记为新确认性测试。新 MIT-BIH TEST 的波形/标注在协议冻结之前不下载、不解析；固定 header 检查不包含任务评分。

## 3. 新真实 A 外部测试：BIDMC → CapnoBase

开发集复用旧研究保存的 BIDMC TRAIN/VAL 输入与人工呼吸标签，只读复制到新实验独立目录。旧 BIDMC TEST 不参与本轮确认性选点。外部测试固定使用全部 42 个 CapnoBase 八分钟病例。

CapnoBase 官方说明其用于评测，不宜用于算法训练或调参。公开 Dataverse API 返回的全部 42 个 `*_8min.mat` 文件均为 `restricted=false`；README 明确可用于研究并要求引用。新实验只在开发阶段获取官方 metadata 与 README，不读取病例波形或标签。[官方数据条目](https://doi.org/10.5683/SP2/NLB8IT)。

根据作者公开读取脚本预先确定字段：`signal.co2.y`、`param.samplingrate.co2`、`labels.co2.startinsp.x`。参考呼吸时间按作者约定除以 CO2 采样率。读取后仅做格式检查、排序和完全重复位置去重，不按估计效果删病例。[公开读取脚本](https://raw.githubusercontent.com/peterhcharlton/info/master/collating_datasets/collate_capnobase_dataset.m)。

**这里压缩的是 CO2 呼吸波形，不是 PPG；开发集是胸阻抗呼吸，测试集是 CO2，存在信号模式和人群迁移。** 因此这是冻结配置的跨域外部验证，不能称为同分布测试或 PPG 呼吸估计。

- 整段记录先用 `resample_poly` 降至 5Hz（Kaiser 参数 5、`padtype='line'`），再取前 448 秒的七个不重叠 64 秒窗口；末 32 秒统一不用。BIDMC 原 125Hz；CapnoBase 原采样率严格读取 metadata，不能写成 125Hz。
- 每条记录用上述共同 5Hz 前 448 秒的均值/标准差做 z 标准化；不使用任何标签。为了使跨模态误差预算有共同尺度，TRAIN/VAL/TEST 使用相同规则。
- 每个记录的 mean/std、窗口到记录的映射作为 `normalization_context` 放入每个实际 JZF1 文件头并计费。这个解码上下文不是免费外部字典。
- CR 的原始量是实际送入编码器的 5Hz float32 数组；不能把降采样或统一截断产生的变化算成压缩收益。每个划分保存原采样 Raw 与 Raw5Hz 的任务指标对比。
- 主消费者：固定 4–65 次/分钟频带内的 Hann 谱峰，`nfft=8*n`。辅助：固定 0.6 秒 Savitzky–Golay 平滑和 0.25×标准差显著度的峰间隔估计。参数不根据新 TEST 调整。
- 参考值为窗口内人工呼吸间隔的均值对应的每分钟呼吸数。参考不足两次呼吸时保留编码结果并报告不可评分原因，不把缺失参考替换为有利值。
- 消费者失败统一用旧 BIDMC TRAIN 有效参考的中位数回退，失败仍计入 MAE；失败率另报。每病例先平均窗口误差，再对病例平均。
- 外部域偏移导致的基线质量变化、原采样与 5Hz 的差异、未匹配成本以及全部正负结果必须完整报告。

## 4. 三组新合成记录

统一 PCG64，`SeedSequence([20261117, family_id, split_id])`；各组 TRAIN=256、VAL=128、TEST=512。每划分二分类精确均衡后随机排列；TEST 使用独立 split seed。所有参数已写入 `SYNTH_POLICY`，不依据 pilot 调整。

| 数据 | 输入机制 | 主任务 | 辅助任务 | 长度/L |
|---|---|---|---|---|
| WeakShape | 两类相反符号的双频模板；gain 对数均匀 0.01–0.30，offset 均匀 -1..1，小相位抖动与相对噪声；保留跨记录幅值异质性 | 固定 TRAIN 字典类别 mAP@10 | 1NN BA | 256/16 |
| WeakPeriod | 首样本固定 1，其余为幅度 0.005–0.020 的弱周期（4/8 样本），随机相位与相对噪声；fs=2.5Hz | 固定去掉已知启动样本后的 Hann 谱峰 MAE | 完整窗口 Hann 谱峰 MAE | 128/16 |
| IIDNegative | 独立高斯噪声，类别均值为 -0.2/+0.2，标准差 1 | TRAIN 类均值质心的均值分类准确率 | 超过 Raw TRAIN 谱峰集中度 95% 分位的伪周期率 | 256/16 |

WeakPeriod 主任务的已知启动样本掩码对所有方法一致，原文件仍编码全部样本，并额外报告不掩码的完整窗口消费者；不把直接计算 R/A 数值作为 downstream 标签。它是特定已知瞬变场景的构造机制检验。

IIDNegative 是有真实均值分类任务的阴性结构对照，不是随机标签。严格的 R/A 可能消耗存储却不改善该任务，应该允许并保留这样的结果。

## 5. 选点隔离、上下文和接口

`prepare(data_root, include_test=False)` 保存不可覆盖的 `PREPARATION.json`、TRAIN/VAL 数组及其 SHA256。`prepare(..., include_test=True, freeze_token=SHA256(PROTOCOL.json))` 只增写 TEST 结果和 `TEST_BINDING.json`，返回合并的内存 manifest，不修改冻结的 TRAIN/VAL manifest。

`load(..., allow_test=True)` 的 TEST 接口只给编码所需 values/ids/groups，不给标签。`evaluate(..., scoring_gate=path)` 才可读取 TEST 目标；它验证 gate 的 `freeze_token`、`selection_frozen=true` 与实际 `SELECTION_PLAN.json` 的 SHA256，不能用一个布尔量绕过。

每个指标输出 consumer、primary、score、方向、独立单位 ID、每单位高为好的 utility 和非劣界限。形状/分类界限 0.01；呼吸/周期 MAE 界限 0.5 次/分钟；伪周期率界限 0.01。`indices` 只用于预定小样本 pilot，TRAIN 字典始终完整。

固定 TRAIN 字典及标签的真实文件大小在 shared_context 中另列；评价标签、原采样审计文件和算法代码不是 decoder 的外部依赖。逐记录归一化的 decoder 上下文则进入实际文件字节，不从成本中省略。

开发进程若在报告元数据字段补齐前启动，可在正式协议不存在时调用 `finalize_development_metadata(data_root, protocol_path)`：保留原 manifest 和前后 SHA 收据，只补 shared_context/最终源码 SHA，不重新取样、不改任何数组。协议或 TEST binding 存在后该操作明确拒绝。

所有新大文件在 C 盘独立目录。没有修改论文、Overleaf、历史实验、历史缓存或对话记忆。
