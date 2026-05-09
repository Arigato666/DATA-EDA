# Thinking Out Loud 数据集理解与 EDA 工作区

这个文件夹现在按阅读顺序整理成 4 层，你按编号看就行：

- `01_sample_session/`
  - 先看一个具体样例：`sub-01 / ses-01`
  - 目的是先看懂数据长什么样

- `02_full_dataset_labels/`
  - 再看全数据集标签结构
  - 目的是搞清楚所有受试者、所有 session 的 trial 分布

- `03_signal_analysis/`
  - 再看更像正式 EDA 的信号分析图
  - 目的是看不同 condition 和不同类别的整体信号差异

- `04_inner_condition/`
  - 最后看已经抽出来的 `Inner` 条件标签数据
  - 目的是为后面四分类建模做准备

- `scripts/`
  - 生成这些内容的脚本

---

## 一、几个关键词先说清楚

### `subject`

就是一个受试者、一个被试。

例如：
- `sub-01` = 第 1 个受试者
- `sub-02` = 第 2 个受试者

### `session`

就是这个受试者的一次完整实验记录。

例如：
- `sub-01 / ses-01`
- `sub-01 / ses-02`
- `sub-01 / ses-03`

可以理解成：同一个人来了 3 次，或者同一个实验被分成 3 场来做。

### `trial`

就是一次具体试次。

一个 session 里面会有很多个 trial。  
每个 trial 的流程模板一样，但：

- 提示方向可能不同：`Up / Down / Right / Left`
- 执行条件可能不同：`Pronounced / Inner / Visualized`

---

## 二、建议你现在按什么顺序看

### 第一步：看 `01_sample_session`

这个文件夹回答的是：

- 原始 `bdf` 长什么样？
- 处理后的 `fif` 长什么样？
- 标签表是什么？
- report 里是什么？

先看这些文件：

- `01_sample_session/tables/sample_session_summary.csv`
- `01_sample_session/tables/sample_session_events.csv`
- `01_sample_session/tables/sample_session_report.csv`

再看这些图：

- `01_sample_session/figures/01_label_distribution.png`
- `01_sample_session/figures/02_raw_bdf_segment.png`
- `01_sample_session/figures/03_trial_heatmap.png`
- `01_sample_session/figures/04_condition_gfp.png`

---

## 三、`01_sample_session` 里的每张图怎么看

### `01_label_distribution.png`

目的：
- 看这个样例 session 里标签分布是否平衡

怎么看：
- 左边是四个方向类别各有多少 trial
- 右边是三种 condition 各有多少 trial

你应该从这张图得到：
- 四个方向类在这个 session 里是平衡的
- 三种 condition 在这个 session 里并不完全平衡

### `02_raw_bdf_segment.png`

目的：
- 看原始连续脑电信号到底长什么样

怎么看：
- 前四条是 EEG 通道
- 后两条是 EXG 通道
- 这是原始 `.bdf` 中截出来的一小段连续信号

你应该从这张图得到：
- 原始数据是连续记录，不是一条条样本表
- EEG 和 EXG 的波形风格明显不同

### `03_trial_heatmap.png`

目的：
- 看处理后单个 trial 的输入形态

怎么看：
- 横轴是时间点
- 纵轴是通道
- 颜色表示该通道在该时间点的幅值大小

你应该从这张图得到：
- 处理后的 EEG 输入本质上是 `通道 × 时间` 的矩阵
- 这就是后面深度学习模型最常用的输入形态

### `04_condition_gfp.png`

目的：
- 比较三种 condition 的整体动态差异

怎么看：
- 三条线分别对应 `Pronounced / Inner / Visualized`
- 横轴是时间
- 纵轴是全局场强（GFP）

你应该从这张图得到：
- 三种 condition 在早期有共同峰值
- 但后续走势并不完全一样
- 说明三种任务不是完全同一种脑过程

---

## 四、`02_full_dataset_labels` 是做什么的

这个文件夹的任务是：

**别再只盯一个样例，而是看完整个数据集的标签结构。**

这里的表：

- `01_all_trials_labels.csv`
  - 全数据集每个 trial 的标签总表
- `02_subject_session_summary.csv`
  - 每个 subject 的每个 session 一共有多少 trial
- `03_subject_class_counts.csv`
  - 每个 subject 的四个方向类别各有多少
- `04_subject_condition_counts.csv`
  - 每个 subject 的三种条件各有多少
- `05_overall_class_counts.csv`
  - 全数据集四个方向类别总数
- `06_overall_condition_counts.csv`
  - 全数据集三种条件总数

这里的图：

- `01_overall_label_distributions.png`
- `02_subject_session_trials_heatmap.png`
- `03_subject_class_heatmap.png`
- `04_subject_condition_heatmap.png`

### 这些图的目的分别是什么

#### `01_overall_label_distributions.png`
- 看全数据集总体上是否平衡

#### `02_subject_session_trials_heatmap.png`
- 看每个受试者在 3 个 session 里的 trial 数是否稳定

#### `03_subject_class_heatmap.png`
- 看每个受试者的四个类别分布是否接近平衡

#### `04_subject_condition_heatmap.png`
- 看每个受试者的三种条件分布是否有偏差

你应该从这一组图得到：
- 全数据集层面是否适合直接做分类
- 有没有明显异常的 subject / session

---

## 五、`03_signal_analysis` 是做什么的

这个文件夹更接近正式 EDA。

表：

- `01_condition_gfp_summary.csv`
- `02_inner_class_gfp_summary.csv`
- `03_condition_psd_curves.csv`

图：

- `01_all_conditions_gfp.png`
- `02_inner_classes_gfp.png`
- `03_all_conditions_psd.png`

### 这些图的目的分别是什么

#### `01_all_conditions_gfp.png`
- 看全数据集三种条件的整体时序差异

#### `02_inner_classes_gfp.png`
- 只看 `Inner` 条件时，四个方向类别的整体动态差异

#### `03_all_conditions_psd.png`
- 看三种条件在频域上的功率谱差异

你应该从这一组图得到：
- 条件之间是否存在整体信号差异
- `Inner` 条件内部四个类别是否有可分性线索
- 频域信息是否值得后面建模时重点考虑

---

## 六、`04_inner_condition` 是做什么的

这个文件夹是为下一步建模准备的。

这里我已经先把 `Inner` 条件相关标签抽出来了：

- `01_all_inner_trials_labels.csv`
- `02_inner_session_summary.csv`
- `03_inner_subject_class_counts.csv`
- `04_inner_overall_class_counts.csv`

这个文件夹的目的就是：

**先把主任务的标签层准备干净。**

因为你后面最自然的第一版主任务就是：

- 只取 `Inner` 条件
- 做 `Up / Down / Right / Left` 四分类

---

## 七、你现在最推荐的工作顺序

1. 先看 `01_sample_session`
   - 搞懂数据文件和单个样例
2. 再看 `02_full_dataset_labels`
   - 搞懂全数据集标签结构
3. 再看 `03_signal_analysis`
   - 看更正式的信号分析图
4. 最后看 `04_inner_condition`
   - 准备后续建模

---

## 八、你现在可以怎么向老师汇报

你现在可以比较清楚地说：

1. 我已经完成了单个样例 session 的数据集理解  
2. 我已经完成了全数据集标签结构分析  
3. 我已经补充了更正式的信号分析图（GFP / PSD）  
4. 我已经抽取了 `Inner` 条件数据，为下一步四分类建模做准备  

---

## 九、下一步最自然的事情

下一步就是：

1. 基于 `04_inner_condition` 的标签
2. 去读取对应的 `eeg-epo.fif`
3. 组织成后面模型可直接用的输入
4. 先做 `Inner` 条件四分类基线

这也是你老师任务里 “Data exploratory analysis | Thinking Out Loud” 之后最顺的推进方式。
