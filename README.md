# LASSO 稀疏回归多算法比较

本项目比较六种最优化算法求解 LASSO：

```math
\min_x \frac{1}{2m}\|Ax-b\|_2^2+\lambda\|x\|_1.
```

项目对应课程第 6、7、8 章：

- 第 6 章：次梯度法、拟牛顿法、光滑化思想。
- 第 7 章：变量分裂、增广拉格朗日、ADMM。
- 第 8 章：复合优化、近端梯度法、FISTA、分块坐标下降。

## 数据集

实验包含三组合成数据和两个 UCI 真实回归数据集。

- `synthetic_gaussian`：独立高斯设计，知道真实稀疏解，可评价支撑集恢复。
- `synthetic_correlated`：相关特征设计，模拟传感器、因子模型、基因变量中的共线性。
- `synthetic_noisy_correlated`：相关特征 + 高噪声，用于测试困难场景。
- `real_bike_sharing`：UCI 共享单车小时级租赁需求，预测 `log(1 + cnt)`。
- `real_wine_quality`：UCI 葡萄酒质量数据，预测质量评分。

合成数据回答“算法能否恢复真实稀疏结构”；真实数据回答“算法在真实预测任务中如何泛化、如何给出特征选择线索”。

## 方法

脚本实现并比较：

- 次梯度法（`Subgradient`）
- 近端梯度法（`ISTA`）
- 加速近端梯度法（`FISTA`）
- 坐标下降法（`CoordinateDescent`）
- 交替方向乘子法（`ADMM`）
- 光滑化 L-BFGS（`SmoothedLBFGS`）

所有算法使用同一训练集、同一验证集选择出的 `lambda`、同一初始化 `x0=0`。运行时间记录的是求解器迭代阶段时间，不完全包含所有预处理开销。

## 环境

Python 依赖见 `requirements.txt`：

```bash
python3 -m pip install -r requirements.txt
```

生成 PDF 需要本机有 XeLaTeX、`ctex` 宏包和 Fandol 字体。当前 `report.tex` 使用 `ctexart` 与 `fontset=fandol`。

## 数据缓存

首次运行会从 UCI 下载原始压缩包，并缓存到 `data/uci/`：

- `data/uci/bike_sharing_dataset.zip`
- `data/uci/wine_quality.zip`

如果离线复现，请保留这两个文件。也可以用 `--data-dir` 指定其他缓存目录。

## 正式复现命令

当前正式报告使用 `outputs_bike_wine/` 作为结果目录。为了避免旧文件残留，重新实验时建议使用新的输出目录；如果要覆盖正式目录，请先确认其中没有需要保留的旧结果。

```bash
python3 lasso_experiment.py --seeds 3 --max-iter 800 --output-dir outputs_bike_wine
python3 generate_latex_report.py --output-dir outputs_bike_wine --report-tex report.tex
xelatex -interaction=nonstopmode report.tex
xelatex -interaction=nonstopmode report.tex
```

更快的测试运行：

```bash
python3 lasso_experiment.py --seeds 1 --max-iter 300 --output-dir outputs_smoke_bike_wine
python3 generate_latex_report.py --output-dir outputs_smoke_bike_wine --report-tex report_smoke.tex
```

如果做更充分实验，可以增加 seed 和迭代预算，例如：

```bash
python3 lasso_experiment.py --seeds 5 --max-iter 1200 --output-dir outputs_bike_wine_seed5
python3 generate_latex_report.py --output-dir outputs_bike_wine_seed5 --report-tex report_seed5.tex
```

## 输出文件

正式交付以 `outputs_bike_wine/` 和 `report.pdf` 为准：

- `outputs_bike_wine/results_summary.csv`：最终指标总表。
- `outputs_bike_wine/dataset_metadata.csv`：数据集规模和来源。
- `outputs_bike_wine/lambda_selection.csv`：验证集选择正则参数过程。
- `outputs_bike_wine/traces.csv`：目标函数和近端残差收敛轨迹。
- `outputs_bike_wine/admm_rho_sensitivity.csv`：ADMM 参数敏感性。
- `outputs_bike_wine/selected_features_real_bike_sharing.csv`：共享单车数据特征选择结果。
- `outputs_bike_wine/selected_features_real_wine_quality.csv`：葡萄酒质量数据特征选择结果。
- `outputs_bike_wine/figures/*.png`：收敛曲线、柱状图、系数恢复图。
- `report.tex` / `report.pdf`：完整中文实验报告。

项目目录中可能还保留 `outputs/`、`outputs_smoke/`、`outputs_smoke_bike_wine/` 等历史或测试输出；这些不是本次正式报告依据。

## 汇报建议

推荐汇报逻辑：

1. 现实背景：高维回归、特征选择、压缩感知。
2. 模型：LASSO 的损失项、`\ell_1` 正则和 KKT 最优性条件。
3. 算法：次梯度法、ISTA、FISTA、坐标下降法、ADMM、光滑化 L-BFGS。
4. 数据：解释为什么同时使用合成数据和真实数据。
5. 结果：比较收敛速度、运行时间、预测误差、稀疏恢复能力。
6. 局限：lambda 网格、seed 数量、真实数据单次划分和光滑化替代目标。
7. 结论：总结不同算法的适用场景。
