# proj01: Cross-Domain Gait Transfer (HuGaDB → LTMM)

**Target venue:** IROS 2026 / Sensors (MDPI) / IEEE Sensors Letters

---

## 这是什么

用轻量级闭式域适应方法（CORAL / TCA），将实验室多传感器步态数据集（HuGaDB, 18人, 6段, 36通道）的模型迁移到社区单传感器数据集（LTMM, 27名老年人含9名帕金森患者, 腰部IMU），解决传感器拓扑不匹配、采样率差异、人群偏移问题。

## 当前状态

| 项目 | 状态 |
|------|------|
| 代码 | ✅ `src/quick_experiment.py`（含 E1-E3 三个实验） |
| 论文 | ✅ `paper/root.tex`（IEEE 双栏格式，完整稿） |
| 数据 | ⚠️ 需手动下载（HuGaDB 公开，LTMM 需 PhysioNet 认证） |
| 结果 | ✅ `results/quick_results.json` |

### 已有实验结果

| 实验 | F1 | Accuracy | 说明 |
|------|-----|----------|------|
| E1: Supervised LOO | 0.981 | 0.993 | 目标域监督上界 |
| E2: Zero-shot | 0.000 | 0.819 | 直接迁移（全偏向多数类） |
| E3: CORAL | 0.730 | 0.873 | CORAL 域适应 |

## 如何使用

### 1. 安装依赖
```bash
pip install -r requirements.txt   # numpy scipy pandas scikit-learn matplotlib wfdb
```

### 2. 获取数据
```bash
python src/download_datasets.py
# HuGaDB: 自动 git clone（CC BY 4.0）
# LTMM:  需要 PhysioNet 认证账户（CITI 培训 + 签署 DUA，约1-2周）
```

### 3. 运行实验
```bash
python src/quick_experiment.py
# 输出: results/quick_results.json（~30分钟）
```

## 文件结构
```
├── src/
│   ├── quick_experiment.py     # 主实验脚本（E1-E3）
│   ├── domain_adaptation.py    # CORAL 实现
│   └── download_datasets.py    # 数据下载工具
├── paper/
│   ├── root.tex                # LaTeX 论文
│   └── ieeeconf.cls            # IEEE 格式文件
├── figures/                    # t-SNE 和混淆矩阵图
├── results/
│   └── quick_results.json      # 实验结果
└── requirements.txt
```

## 投稿还需要做什么

### 必须完成
1. **补 TCA 实验**：论文提到了 TCA 但只有 CORAL 结果，需要补实验或删描述
2. **PhysioNet 数据访问**：LTMM 需完成 CITI 培训 + DUA 签署（~1-2周流程）
3. **统计检验**：当前无 p-value / 置信区间，至少补 paired t-test 或 Wilcoxon
4. **增加可视化**：当前仅有 t-SNE + 混淆矩阵 PNG，需补域分布对比图、ROC 曲线

### 建议改进
5. **增加域适应基线**：仅 CORAL 一种方法太单薄，补 MMD / JDA / DeepCORAL 等
6. **多传感器位置实验**：目前仅用 HuGaDB 的 RT shank 段，可探索其他部位
7. **多次运行**：E3 是单次运行，需报告多 fold 的均值±标准差
8. **分析 E2 失败原因**：E2 的 F1=0（全部预测为多数类）需要在论文中分析原因

### 适合的投稿目标
| 类型 | 目标 | 说明 |
|------|------|------|
| 期刊 | Sensors (MDPI, IF~3.4), IEEE Sensors Letters, JNER | 扩展后适合 |
| 会议 | IROS workshop, IEEE EMBC, IEEE BSN | 当前状态适合 workshop/短文 |

**难度评估**：方法简单（CORAL 是 2016 年的方法），当前适合 workshop 或短文；补充更多基线和统计后可投期刊。
