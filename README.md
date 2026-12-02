# 机器学习：P-R 曲线与 AUC 推导

本作业包含两部分：
1. 绘制 P-R（Precision-Recall）曲线
2. 证明 AUC = 1 − ℓrank

## 1. P-R 曲线绘制

P-R 曲线以召回率（Recall）为横轴、精确率（Precision）为纵轴，反映分类器在不同阈值下的性能权衡。

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc

# 示例：假设真实标签与预测得分
y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0])
y_score = np.array([0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45,
                    0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1])

precision, recall, _ = precision_recall_curve(y_true, y_score)
pr_auc = auc(recall, precision)

plt.figure(figsize=(6, 5))
plt.plot(recall, precision, marker='o', linewidth=2, label=f'P-R curve (AUC={pr_auc:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('P-R Curve')
plt.xlim([0, 1])
plt.ylim([0, 1])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('pr_curve.png', dpi=200)
plt.show()
```

## 2. 证明 AUC = 1 − ℓrank

### 定义

- 设正例集合为 D⁺，负例集合为 D⁻，|D⁺| = m⁺，|D⁻| = m⁻。
- 排序损失（rank loss）：

  ℓrank = (1 / (m⁺m⁻)) · Σ_{x⁺∈D⁺} Σ_{x⁻∈D⁻} [ 𝕀(f(x⁺) < f(x⁻)) + ½·𝕀(f(x⁺) = f(x⁻)) ]

- AUC 定义为：

  AUC = (1 / (m⁺m⁻)) · Σ_{x⁺∈D⁺} Σ_{x⁻∈D⁻} [ 𝕀(f(x⁺) > f(x⁻)) + ½·𝕀(f(x⁺) = f(x⁻)) ]

### 证明

对任意一对正负样本 (x⁺, x⁻)，三个指示函数的取值满足互斥且完备：

  𝕀(f(x⁺) > f(x⁻)) + 𝕀(f(x⁺) < f(x⁻)) + 𝕀(f(x⁺) = f(x⁻)) = 1

于是：

  AUC + ℓrank
  = (1/(m⁺m⁻)) ΣΣ [ 𝕀(>) + ½𝕀(=) ] + (1/(m⁺m⁻)) ΣΣ [ 𝕀(<) + ½𝕀(=) ]
  = (1/(m⁺m⁻)) ΣΣ [ 𝕀(>) + 𝕀(<) + 𝕀(=) ]
  = (1/(m⁺m⁻)) ΣΣ 1
  = (1/(m⁺m⁻)) · m⁺m⁻
  = 1

因此：

  **AUC = 1 − ℓrank**  ∎

## 文件结构

```
.
├── pr_auc.py        # P-R 曲线绘制脚本
└── README.md        # 本说明（含 AUC 推导）
```

## 运行

```bash
pip install numpy matplotlib scikit-learn
python pr_auc.py
```

## 许可证

本项目仅用于学习与实验目的。
