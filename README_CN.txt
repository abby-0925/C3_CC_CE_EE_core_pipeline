C3 × Hansen 4S156：CC / CE / EE 核心节点—FDC/SDC—临床关联分析
====================================================================

一、总体逻辑
------------
156×156受体相似性网络
    ↓
CC / CE / EE分别提取核心节点
    ↓
C3每位患者的FDC/SDC投射到这些核心节点
    ↓
生成连续core-targeting指标
    ↓
NIHSS总分、NIHSS条目、3/6/12月mRS模型

二、为什么三个block不能用同一种hub
-------------------------------
CC与EE都是“组内方阵网络”，使用：
- weighted strength
- eigenvector centrality
- nodal efficiency
并在10%-30%多个density下积分。

CE是100×56双部网络，使用：
- bipartite weighted strength
- SVD/HITS-like centrality

CE进一步拆成：
- CE_abs：强跨区块关系，不考虑正负
- CE_neg：负相似/分离界面
- CE_pos：正相似/耦合界面

当前结果里CE对标准化方式比EE敏感，所以：
- EE核心更适合作为主结果
- CE核心必须优先看robust_core或strict_core

三、核心节点三级定义
-------------------
primary_core：
PRIMARY Hansen-anchored矩阵中importance top20%

robust_core：
PRIMARY和whole156-zscore敏感性矩阵中均为top20%

strict_core：
robust_core，并且19次leave-one-receptor-out中至少70%仍为core

四、运行顺序
------------

1) 核心节点
python 01_extract_CC_CE_EE_core_nodes.py

关键输出：
results_4S156_Hansen_extended_156/core_node_analysis/
  01_CC_node_importance.csv
  02_EE_node_importance.csv
  03_CE_abs_cortex_node_importance.csv
  04_CE_abs_extra_node_importance.csv
  05_CE_neg_cortex_node_importance.csv
  06_CE_neg_extra_node_importance.csv
  07_CE_pos_cortex_node_importance.csv
  08_CE_pos_extra_node_importance.csv
  10_core_node_sets_for_C3.csv
  11_core_nodes_only.csv
  12_core_summary.csv

2) C3 FDC/SDC分割到4S156
已写入默认目录：
FDC:
/data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/FDCImg
SDC:
/data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/SDCImg

如果4S156 atlas路径不同：
python 02a_extract_C3_4S156_roi_metrics.py \
  --atlas "/真实路径/tpl-MNI152NLin6Asym_atlas-4S156Parcels_res-01_dseg.nii.gz"

推荐主输入：
FDC：C3_FDC_abs_mean_4S156.csv
SDC：C3_SDC_mean_4S156.csv

3) 计算患者核心靶向指标
python 02b_compute_C3_core_targeting_metrics.py

关键输出：
results_4S156_Hansen_extended_156/C3_core_damage/
  01_C3_patient_core_targeting_metrics.csv

重点变量：
CC/EE
- *_core_mean
- *_core_weighted
- *_core_specificity
- *_target_rho
- *_top20_precision
- *_core_hit_fraction
- *_core_pair_mass

CE
- *_CE_abs_combined
- *_CE_neg_combined
- *_CE_pos_combined
- *_CE_*_core_pair_mass

受体相似性加权共损伤
- *_NTS_CC_positive
- *_NTS_CE_negative_abs
- *_NTS_EE_positive

最重要的解释：
core_specificity =
核心区负担 - 同block非核心区负担

如果它显著，比单纯core_mean更能回答：
“这个患者不是总体FDC/SDC更多，而是特别打在网络核心上。”

4) 临床模型
python 03_run_C3_clinical_associations.py \
  --clinical "/你的C3临床表.csv"

模型：
A_NIHSS：
  log1p + HC3稳健OLS

D_NIHSS：
  同时校正A_NIHSS

NIHSS item：
  ordinal logistic
  调整 NIHSS_total - 当前item

m3/m6/m12_mRS：
  ordinal logistic主分析
  mRS>=3二分类敏感性

自动识别并在存在时排除对应月份：
m3_IS / m3_ICH
m6_IS / m6_ICH
m12_IS / m12_ICH
等于1的患者。

所有模型均校正同模态global burden及：
age、sex、lesion volume、lesion side、CST load、H_HYPT、H_DIAB。

5) 联合模型与患者表型
python 04_joint_CC_CE_EE_models_and_profiles.py \
  --clinical "/你的C3临床表.csv"

联合模型：
CC_core_weighted + CE_abs_combined + EE_core_weighted
同时进入，用于比较独立贡献。

探索性患者表型：
none / CC_only / CE_only / EE_only / multi
以本队列75%分位数定义，不作为主推断。

五、推荐论文主分析顺序
--------------------
第一层：网络核心
- CC、EE用多density hub
- CE用双部bridge centrality
- 报告primary / robust / strict

第二层：患者是否“打在核心”
优先：
1. core_weighted
2. core_specificity
3. target_rho
4. core_hit_fraction
5. core_pair_mass

第三层：临床关联
每个metric均控制global FDC/SDC。
因此如果仍显著，说明“位置”提供超过“总量”的信息。

第四层：区块独立贡献
joint model同时进入CC/CE/EE。

六、当前数据下的优先级建议
------------------------
根据目前结果：
- EE内部结构在两种标准化下最稳定
- CE相对不稳定
因此建议主线优先：
1. EE核心节点
2. CC核心节点
3. CE_abs/CE_neg作为探索性

FDC：
主定位指标使用abs_mean。
signed_mean用于方向性敏感性，不作为“是否落在核心”的主指标。

七、NIHSS条目
-------------
当前C3流程曾使用：
NIHSS_1a
NIHSS_2
NIHSS_5a
NIHSS_5b
NIHSS_6a
NIHSS_6b
NIHSS_8
NIHSS_9
NIHSS_10
NIHSS_11

item模型中使用：
NIHSS_other = NIHSS_total - item
而不是直接把NIHSS_total与item同时放入模型。
