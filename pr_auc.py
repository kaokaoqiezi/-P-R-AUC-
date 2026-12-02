# -*- coding: utf-8 -*-
"""
P-R 曲线绘制

以召回率(Recall)为横轴、精确率(Precision)为纵轴绘制 P-R 曲线，
并计算曲线下面积 PR-AUC。
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc


def main():
    # 示例数据：真实标签与预测得分
    y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0])
    y_score = np.array([0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45,
                        0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1])

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, marker='o', linewidth=2,
             label=f'P-R curve (AUC={pr_auc:.2f})')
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

    print(f'PR-AUC = {pr_auc:.4f}')


if __name__ == '__main__':
    main()
