#!/usr/bin/env python3
"""Generate a Chinese LaTeX report for the LASSO experiments."""

from __future__ import annotations

import math
import textwrap
import argparse
from pathlib import Path

import pandas as pd


OUT_DIR = Path("outputs_bike_wine")
FIG_DIR = OUT_DIR / "figures"
REPORT_TEX = Path("report.tex")


DATASET_ORDER = [
    "synthetic_gaussian",
    "synthetic_correlated",
    "synthetic_noisy_correlated",
    "real_bike_sharing",
    "real_wine_quality",
]

DATASET_LABELS = {
    "synthetic_gaussian": "S1 独立高斯",
    "synthetic_correlated": "S2 相关特征",
    "synthetic_noisy_correlated": "S3 高噪声相关",
    "real_bike_sharing": "R1 共享单车",
    "real_wine_quality": "R2 葡萄酒质量",
}

ALGO_LABELS = {
    "Subgradient": "次梯度法",
    "ISTA": "ISTA",
    "FISTA": "FISTA",
    "CoordinateDescent": "坐标下降",
    "ADMM": "ADMM",
    "SmoothedLBFGS": "光滑 L-BFGS",
}

KIND_LABELS = {"synthetic": "合成", "real": "真实"}


def esc(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def fmt_float(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    if abs(float(value)) >= 1000 or (0 < abs(float(value)) < 1e-3):
        return f"{float(value):.{digits}e}"
    return f"{float(value):.{digits}f}"


def make_dataset_table(metadata: pd.DataFrame) -> str:
    rows = []
    seen = set()
    for name in DATASET_ORDER:
        row = metadata[metadata["dataset"] == name].iloc[0]
        if name in seen:
            continue
        seen.add(name)
        rows.append(
            " & ".join(
                [
                    esc(DATASET_LABELS[name]),
                    esc(KIND_LABELS.get(row["kind"], row["kind"])),
                    str(int(row["train_samples"])),
                    str(int(row["val_samples"])),
                    str(int(row["test_samples"])),
                    str(int(row["features"])),
                ]
            )
            + r" \\"
        )
    return "\n".join(rows)


def aggregate_results(results: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        results.groupby(["dataset", "algorithm"], as_index=False)
        .agg(
            test_mse=("test_mse", "mean"),
            final_objective=("final_objective", "mean"),
            runtime_sec=("runtime_sec", "mean"),
            nnz=("nnz", "mean"),
            final_prox_residual=("final_prox_residual", "mean"),
            best_objective_gap=("best_objective_gap", "mean"),
            support_f1=("support_f1", "mean"),
        )
        .sort_values(["dataset", "algorithm"])
    )
    dataset_rank = {name: i for i, name in enumerate(DATASET_ORDER)}
    grouped["rank"] = grouped["dataset"].map(dataset_rank)
    return grouped.sort_values(["rank", "algorithm"])


def make_result_table(results: pd.DataFrame) -> str:
    grouped = aggregate_results(results)
    rows = []
    for _, row in grouped.iterrows():
        rows.append(
            " & ".join(
                [
                    esc(DATASET_LABELS[row["dataset"]]),
                    esc(ALGO_LABELS.get(row["algorithm"], row["algorithm"])),
                    fmt_float(row["test_mse"]),
                    fmt_float(row["best_objective_gap"]),
                    fmt_float(row["final_prox_residual"]),
                    fmt_float(row["runtime_sec"]),
                    fmt_float(row["nnz"], 1),
                    fmt_float(row["support_f1"], 3),
                ]
            )
            + r" \\"
        )
    return "\n".join(rows)


def make_best_table(results: pd.DataFrame) -> str:
    grouped = aggregate_results(results)
    rows = []
    for name in DATASET_ORDER:
        sub = grouped[grouped["dataset"] == name]
        if sub.empty:
            continue
        best = sub.loc[sub["test_mse"].idxmin()]
        rows.append(
            " & ".join(
                [
                    esc(DATASET_LABELS[name]),
                    esc(ALGO_LABELS.get(best["algorithm"], best["algorithm"])),
                    fmt_float(best["test_mse"]),
                    fmt_float(best["final_objective"]),
                    fmt_float(best["nnz"], 1),
                ]
            )
            + r" \\"
        )
    return "\n".join(rows)


def make_feature_rows(path: Path, algorithm: str = "FISTA", top_k: int = 10) -> str:
    df = pd.read_csv(path)
    if algorithm in set(df["algorithm"]):
        df = df[df["algorithm"] == algorithm]
    else:
        df = df[df["algorithm"] == df["algorithm"].iloc[0]]
    df = df.sort_values("abs_coefficient", ascending=False).head(top_k)
    rows = []
    for _, row in df.iterrows():
        rows.append(
            " & ".join(
                [
                    esc(ALGO_LABELS.get(row["algorithm"], row["algorithm"])),
                    esc(row["feature"]),
                    fmt_float(row["coefficient"]),
                ]
            )
            + r" \\"
        )
    return "\n".join(rows)


def figure_triplet(dataset: str) -> str:
    label = DATASET_LABELS[dataset]
    figures = [
        (f"objective_{dataset}_seed0.png", "目标函数--迭代次数"),
        (f"objective_time_{dataset}_seed0.png", "目标函数--时间"),
        (f"residual_{dataset}_seed0.png", "近端残差--迭代次数"),
    ]
    body = []
    for file_name, caption in figures:
        body.append(
            textwrap.dedent(
                f"""
                \\begin{{subfigure}}{{0.32\\textwidth}}
                  \\centering
                  \\includegraphics[width=\\linewidth]{{{FIG_DIR / file_name}}}
                  \\caption{{{caption}}}
                \\end{{subfigure}}
                """
            ).strip()
        )
    return textwrap.dedent(
        f"""
        \\begin{{figure}}[H]
          \\centering
          {'\\hfill'.join(body)}
          \\caption{{{label} 的三类收敛曲线（seed=0）。}}
        \\end{{figure}}
        """
    )


def figure_single(path: Path, caption: str) -> str:
    return textwrap.dedent(
        f"""
        \\begin{{figure}}[H]
          \\centering
          \\includegraphics[width=0.86\\textwidth]{{{path}}}
          \\caption{{{caption}}}
        \\end{{figure}}
        """
    )


def main(output_dir: Path = OUT_DIR, report_tex_path: Path = REPORT_TEX) -> None:
    global OUT_DIR, FIG_DIR, REPORT_TEX
    OUT_DIR = Path(output_dir)
    FIG_DIR = OUT_DIR / "figures"
    REPORT_TEX = Path(report_tex_path)

    results = pd.read_csv(OUT_DIR / "results_summary.csv")
    metadata = pd.read_csv(OUT_DIR / "dataset_metadata.csv")
    lambda_df = pd.read_csv(OUT_DIR / "lambda_selection.csv")
    lambda_best = lambda_df.sort_values("validation_mse").groupby(["dataset", "seed"], as_index=False).first()

    synthetic = results[results["kind"] == "synthetic"]
    f1_rank = synthetic.groupby("algorithm")["support_f1"].mean().sort_values(ascending=False)
    real = results[results["kind"] == "real"]
    real_mse_rank = real.groupby("algorithm")["test_mse"].mean().sort_values()
    grouped_results = aggregate_results(results)
    metric_table = grouped_results.set_index(["dataset", "algorithm"])
    synthetic_seed_count = int(synthetic["seed"].nunique()) if not synthetic.empty else 0
    min_lambda_ratio_hits = int(
        (lambda_best["lambda_ratio"] == lambda_best["lambda_ratio"].min()).sum()
        if "lambda_ratio" in lambda_best.columns and not lambda_best.empty
        else 0
    )

    def metric(dataset: str, algorithm: str, column: str, digits: int = 4) -> str:
        return fmt_float(metric_table.loc[(dataset, algorithm), column], digits)

    tex = rf"""
\documentclass[UTF8,zihao=-4,fontset=fandol]{{ctexart}}
\usepackage[a4paper,margin=2.2cm]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,longtable,float,graphicx,caption,subcaption,hyperref,array}}
\usepackage{{xcolor}}
\hypersetup{{colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue}}
\setlength{{\parskip}}{{0.35em}}
\setlength{{\parindent}}{{2em}}
\setlength{{\emergencystretch}}{{3em}}
\title{{LASSO 稀疏回归多算法比较实验报告}}
\author{{最优化理论期末项目}}
\date{{2026年6月12日}}

\begin{{document}}
\maketitle

\begin{{abstract}}
本文围绕 LASSO 稀疏回归模型
\[
  \min_x F(x)=\frac{{1}}{{2m}}\|Ax-b\|_2^2+\lambda\|x\|_1
\]
比较次梯度法、近端梯度法（ISTA）、加速近端梯度法（FISTA）、坐标下降法、交替方向乘子法（ADMM）和光滑化 L-BFGS 六类算法。
实验包括三组合成稀疏线性模型和两个真实 UCI 回归数据集：共享单车租赁需求数据与葡萄酒质量数据。
合成数据用于检验算法的稀疏支撑恢复能力；真实数据用于检验预测误差、稀疏特征选择和可解释性。
结果显示，FISTA 在优化精度上最稳定，测试误差通常达到或接近最优；
坐标下降法和 ADMM 在解质量上接近 FISTA，但运行时间和收敛速度受特征规模、迭代预算与参数选择影响；
次梯度法是理论上直接的非光滑基线，但收敛速度与稀疏恢复效果明显落后；
光滑化 L-BFGS 对光滑近似目标下降较快，但会牺牲精确稀疏性。
\end{{abstract}}

\section{{问题背景与模型}}
LASSO 的核心思想是在最小二乘损失外加入 $\ell_1$ 正则项。
该正则项既能控制模型复杂度，也会诱导大量系数变为零，因此适合高维回归、变量筛选和压缩感知。
本项目将同一个模型作为统一实验平台，用它连接教材第六章的无约束/非光滑算法、
第七章的增广拉格朗日思想，以及第八章的复合优化算法。

记 $f(x)=\frac{{1}}{{2m}}\|Ax-b\|_2^2$，$g(x)=\lambda\|x\|_1$。
则 LASSO 是典型复合优化问题 $\min_x f(x)+g(x)$，其中 $f$ 光滑凸，$g$ 非光滑凸。
实验统一采用训练集选择模型参数，在验证集上选择 $\lambda$，最后在测试集上报告泛化误差。

\subsection{{最优性条件与稀疏性来源}}
LASSO 的一阶最优性条件为
\[
0\in \frac{{1}}{{m}}A^\top(Ax-b)+\lambda\partial\|x\|_1.
\]
逐坐标写为
\[
\begin{{cases}}
\nabla_j f(x)=-\lambda\operatorname{{sign}}(x_j), & x_j\ne 0,\\
|\nabla_j f(x)|\le \lambda, & x_j=0.
\end{{cases}}
\]
这说明当某一坐标上的损失梯度幅度不足以超过阈值 $\lambda$ 时，该坐标可以停在 0。
因此 $\ell_1$ 正则不是简单地缩小系数，而是通过次微分区间 $[-\lambda,\lambda]$ 诱导精确稀疏。
同时，若
\[
\lambda\ge\lambda_{{\max}}=\left\|\frac{{1}}{{m}}A^\top b\right\|_\infty,
\]
则 $x=0$ 满足上述条件并成为最优解。这也是本实验用 $\lambda_{{\max}}$ 归一化正则参数网格的原因。

\subsection{{与教材第六至八章的对应关系}}
\begin{{table}}[H]
\centering
\caption{{本项目与教材章节的对应关系}}
\begin{{tabular}}{{l>{{\raggedright\arraybackslash}}p{{11cm}}}}
\toprule
章节 & 在本项目中的体现 \\
\midrule
第六章 & 非光滑凸问题的次梯度法；将 $\ell_1$ 项光滑化后使用 L-BFGS/拟牛顿思想。\\
第七章 & 变量分裂、增广拉格朗日函数、KKT 条件与 ADMM 的原始/对偶残差解释。\\
第八章 & 复合优化结构 $f+g$、软阈值近端算子、ISTA/FISTA、分块坐标下降。\\
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{数据集设计}}
表 \ref{{tab:data}} 给出所有数据集规模。合成数据的优势是知道真实稀疏系数 $x^\star$，
因此可以计算恢复误差、支撑集精确率、召回率与 F1；真实数据不知道真实支撑，
所以主要分析测试均方误差、非零特征数、近端残差和被选中特征。

\begin{{table}}[H]
\centering
\caption{{实验数据集规模}}
\label{{tab:data}}
\begin{{tabular}}{{llrrrr}}
\toprule
数据集 & 类型 & 训练 & 验证 & 测试 & 特征数 \\
\midrule
{make_dataset_table(metadata)}
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{合成数据。}}
S1 使用独立高斯设计，$m_{{train}}=250,n=500,s=25,\mathrm{{SNR}}=20$dB；
S2 使用相关设计，$m_{{train}}=300,n=600,s=35,\rho=0.7,\mathrm{{SNR}}=20$dB；
S3 保持 S2 的相关性但将信噪比降至 10dB。
每个合成设置重复 {synthetic_seed_count} 个随机种子，并在汇总表中报告平均结果。

\paragraph{{共享单车数据。}}
数据来自 UCI 共享单车租赁需求数据：
\url{{https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip}}。
使用小时级租赁记录，以 $\log(1+\mathrm{{cnt}})$ 为目标变量。
特征包括季节、年份、月份、小时、工作日、节假日、天气状态，以及温度、体感温度、湿度、风速；
在此基础上加入 one-hot 编码、连续变量二次项、连续变量交互项以及连续变量与小时/季节/天气哑变量的交互项，
最终得到 207 维特征。

\paragraph{{葡萄酒质量数据。}}
数据来自 UCI 葡萄酒质量数据：
\url{{https://archive.ics.uci.edu/static/public/186/wine+quality.zip}}。
将红葡萄酒和白葡萄酒样本合并，以质量评分 quality 为目标变量。
特征包括固定酸度、挥发酸、柠檬酸、残糖、氯化物、游离二氧化硫、总二氧化硫、密度、pH、硫酸盐、酒精度以及酒类型；
加入二次项和交互项后得到 89 维特征。

\section{{算法与实验流程}}
\subsection{{比较算法}}
\paragraph{{次梯度法。}}
次梯度法直接处理非光滑项，取
\[
d^k=\nabla f(x^k)+\lambda s^k,\qquad s_j^k\in \partial |x_j^k|.
\]
当 $x_j^k=0$ 时，$\partial |x_j^k|=[-1,1]$，程序中采用 $s_j^k=\operatorname{{sign}}(x_j^k)$ 作为一个具体选择。
步长为 $\alpha_k=\alpha_0/\sqrt{{k+1}}$，对应非光滑凸优化中较保守的 $O(1/\sqrt{{k}})$ 收敛行为。

\paragraph{{近端梯度法（ISTA）与 FISTA。}}
记 $L=\lambda_{{\max}}(A^\top A/m)=\|A\|_2^2/m$ 为 $\nabla f$ 的 Lipschitz 常数，
软阈值算子为 $S_\tau(t)=\operatorname{{sign}}(t)\max(|t|-\tau,0)$。
ISTA 迭代为
  \[
  x^{{k+1}}=S_{{\lambda/L}}\left(x^k-\frac{{1}}{{L}}\nabla f(x^k)\right),
  \]
其函数值收敛阶为 $O(1/k)$。FISTA 在此基础上加入 Nesterov 外推：
\[
y^k=x^k+\frac{{t_{{k-1}}-1}}{{t_k}}(x^k-x^{{k-1}}),
\]
再在 $y^k$ 处做同样的近端梯度步，理论函数值收敛阶提升到 $O(1/k^2)$。

\paragraph{{坐标下降法。}}
固定其他坐标后，LASSO 的一维子问题有软阈值闭式更新：
\[
x_j \leftarrow \frac{{S_\lambda(a_j^\top r_j/m)}}{{\|a_j\|_2^2/m}},
\]
其中 $r_j$ 表示把第 $j$ 个变量贡献加回后的残差。表中的一次 iteration 对坐标下降而言是一轮完整坐标扫描。

\paragraph{{交替方向乘子法（ADMM）。}}
ADMM 引入变量分裂 $x=z$：
\[
  \min_{{x,z}}\frac{{1}}{{2m}}\|Ax-b\|^2+\lambda\|z\|_1,\quad x-z=0,
\]
scaled ADMM 的三步更新为
\[
x^{{k+1}}=(A^\top A/m+\rho I)^{{-1}}\left(A^\top b/m+\rho(z^k-u^k)\right),
\]
\[
z^{{k+1}}=S_{{\lambda/\rho}}(x^{{k+1}}+u^k),\qquad
u^{{k+1}}=u^k+x^{{k+1}}-z^{{k+1}}.
\]
其中原始残差 $r^k=x^k-z^k$ 衡量变量分裂约束满足程度，对偶残差 $s^k=\rho(z^k-z^{{k-1}})$ 衡量对偶变量稳定性。

\paragraph{{光滑化 L-BFGS。}}
光滑化 L-BFGS 用 $\sqrt{{x_i^2+\epsilon^2}}$ 近似 $|x_i|$ 后使用拟牛顿方法。
该方法求解的是光滑替代问题，不是原始 LASSO；因此目标下降可能很快，但一般不会产生精确零系数，近端残差也不能与原问题的精确近端类算法完全等价比较。

\subsection{{参数选择与评价指标}}
正则参数使用
\[
\lambda_{{\max}}=\frac{{1}}{{m}}\|A^\top b\|_\infty
\]
并在 $\{{0.005,0.01,0.02,0.05,0.1,0.2\}}\lambda_{{\max}}$ 上用验证集均方误差选择。
主要指标包括测试均方误差、最终目标值、相对实验最佳目标差、近端残差、运行时间、非零系数个数；
合成数据额外报告支撑集 F1。

本文使用的近端残差定义为
\[
\left\|L\left(x-\operatorname{{prox}}_{{g/L}}\left(x-\frac{{1}}{{L}}\nabla f(x)\right)\right)\right\|_\infty .
\]
该残差为 0 时等价于满足复合优化一阶最优性条件。
“相对实验最佳目标差”是同一数据集、同一 seed 下各算法最终目标值与最小最终目标值的差，
并不声称已经知道真实最优值 $F^\star$。
运行时间统计的是求解器迭代阶段时间，部分预处理如 Lipschitz 常数估计或 ADMM 分解不完全计入，因此仅用于同一实现下的粗略比较。

\section{{实验结果总览}}
表 \ref{{tab:best}} 给出每个数据集按测试均方误差选择的最好方法；合成数据先对 {synthetic_seed_count} 个 seed 求平均，再选择最佳算法。
需要注意，
真实数据的测试误差反映泛化性能，而近端残差和目标差反映优化精度；两者不总是完全一致。

\begin{{table}}[H]
\centering
\caption{{每个数据集测试均方误差最佳算法（按平均结果选择）}}
\label{{tab:best}}
\begin{{tabular}}{{llrrr}}
\toprule
数据集 & 最佳算法 & 测试均方误差 & 平均目标值 & 平均非零数 \\
\midrule
{make_best_table(results)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begingroup
\tiny
\setlength{{\tabcolsep}}{{2pt}}
\begin{{longtable}}{{llrrrrrr}}
\caption{{所有算法在各数据集上的平均结果。合成数据对 {synthetic_seed_count} 个随机种子取平均，真实数据为一次固定划分。}}\\
\toprule
数据集 & 算法 & 测试误差 & 目标差 & 近端残差 & 时间 & 非零数 & F1 \\
\midrule
\endfirsthead
\toprule
数据集 & 算法 & 测试误差 & 目标差 & 近端残差 & 时间 & 非零数 & F1 \\
\midrule
\endhead
{make_result_table(results)}
\bottomrule
\end{{longtable}}
\endgroup

\section{{总体图表}}
图 \ref{{fig:summary}} 给出测试误差、运行时间和合成数据支撑恢复 F1 的汇总。
整体来看，FISTA 在目标值和近端残差上最稳定，测试误差也通常接近最好结果；
坐标下降法和 ADMM 的最终解也很接近，但它们的时间表现依赖实现细节和参数；
次梯度法的测试误差和残差均明显较差。

\begin{{figure}}[H]
  \centering
  \begin{{subfigure}}{{0.32\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{FIG_DIR / "summary_test_mse.png"}}}
    \caption{{测试均方误差}}
  \end{{subfigure}}\hfill
  \begin{{subfigure}}{{0.32\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{FIG_DIR / "summary_runtime.png"}}}
    \caption{{运行时间}}
  \end{{subfigure}}\hfill
  \begin{{subfigure}}{{0.32\textwidth}}
    \centering
    \includegraphics[width=\linewidth]{{{FIG_DIR / "summary_support_f1.png"}}}
    \caption{{合成数据支撑 F1}}
  \end{{subfigure}}
  \caption{{跨数据集汇总结果。时间为求解器迭代阶段时间，合成数据为 {synthetic_seed_count} 个 seed 平均。}}
  \label{{fig:summary}}
\end{{figure}}

\section{{合成数据分析}}
合成数据的主要作用是检验算法是否真正找回稀疏结构。平均支撑 F1 排名为：
{", ".join([f"{esc(ALGO_LABELS.get(k, k))} ({v:.3f})" for k, v in f1_rank.items()])}。
可以看到，FISTA、坐标下降法、ADMM、ISTA 的支撑恢复能力接近，
而次梯度法和光滑化 L-BFGS 明显偏弱。光滑化 L-BFGS 的弱点来自光滑化：
它优化的是近似目标，许多小系数不会被精确压成 0。

{figure_triplet("synthetic_gaussian")}
{figure_single(FIG_DIR / "coefficients_synthetic_gaussian_seed0.png", "S1 中真实系数与 FISTA/强基线估计系数对比；图中只展示真实支撑和预测支撑相关坐标。")}

S1 是最标准的稀疏恢复场景。FISTA、ISTA、ADMM 和坐标下降法都能收敛到几乎相同的目标值；
按 {synthetic_seed_count} 个 seed 平均，FISTA、ADMM、坐标下降法的测试误差分别为
{metric("synthetic_gaussian", "FISTA", "test_mse")}、{metric("synthetic_gaussian", "ADMM", "test_mse")}、{metric("synthetic_gaussian", "CoordinateDescent", "test_mse")}。
次梯度法的测试误差达到 {metric("synthetic_gaussian", "Subgradient", "test_mse")}，且近端残差为
{metric("synthetic_gaussian", "Subgradient", "final_prox_residual")}，
说明直接次梯度法虽然形式简单，但作为数值求解器效率较低。

{figure_triplet("synthetic_correlated")}
{figure_single(FIG_DIR / "coefficients_synthetic_correlated_seed0.png", "S2 中真实系数与估计系数对比；图中只展示真实支撑和预测支撑相关坐标。")}

S2 加入特征相关性后，支撑恢复变困难。相关变量之间具有替代性，LASSO 可能选择与真实变量高度相关的邻近变量。
因此 F1 下降是正常现象。FISTA 平均测试误差为 {metric("synthetic_correlated", "FISTA", "test_mse")}，
坐标下降法为 {metric("synthetic_correlated", "CoordinateDescent", "test_mse")}，
二者非常接近；ADMM 的测试误差为 {metric("synthetic_correlated", "ADMM", "test_mse")}，
主要受罚参数和有限迭代预算影响，残差下降速度略慢。

{figure_triplet("synthetic_noisy_correlated")}
{figure_single(FIG_DIR / "coefficients_synthetic_noisy_correlated_seed0.png", "S3 中真实系数与估计系数对比；图中只展示真实支撑和预测支撑相关坐标。")}

S3 同时具有相关特征和高噪声，因此测试误差显著上升。此时各近端类方法的测试均方误差接近，
其中 ISTA、ADMM、FISTA 的平均测试误差分别为
{metric("synthetic_noisy_correlated", "ISTA", "test_mse")}、{metric("synthetic_noisy_correlated", "ADMM", "test_mse")}、
{metric("synthetic_noisy_correlated", "FISTA", "test_mse")}。
这说明统计噪声已经成为主导因素；但从优化角度看，FISTA 的相对实验最佳目标差为
{metric("synthetic_noisy_correlated", "FISTA", "best_objective_gap")}，仍能更稳定地逼近原始 LASSO 解。

\section{{真实数据分析}}
\subsection{{共享单车租赁需求数据}}
共享单车数据的目标是预测小时租赁需求的对数。该数据具有明显的时间周期性和天气影响。
从特征选择结果看，FISTA 选中的非零变量约 49 个，坐标下降法约 48 个，
而次梯度法和光滑化 L-BFGS 保留了更多变量，稀疏性较弱。

{figure_triplet("real_bike_sharing")}

共享单车数据上测试均方误差最低的是坐标下降法，FISTA 和光滑化 L-BFGS 非常接近。
具体地，坐标下降法、FISTA、光滑化 L-BFGS 的测试误差分别为
{metric("real_bike_sharing", "CoordinateDescent", "test_mse")}、{metric("real_bike_sharing", "FISTA", "test_mse")}、
{metric("real_bike_sharing", "SmoothedLBFGS", "test_mse")}。
但 FISTA 的近端残差为 {metric("real_bike_sharing", "FISTA", "final_prox_residual", 6)}，
低于坐标下降法的 {metric("real_bike_sharing", "CoordinateDescent", "final_prox_residual", 6)}，
说明它对原始 LASSO 目标的求解更精确。
被选中特征集中，凌晨小时变量（如 hr\_3、hr\_4、hr\_5）通常具有负系数，
通勤高峰小时、温度和体感温度通常具有正贡献；这些相关性与共享单车需求的现实规律一致。

\begin{{table}}[H]
\centering
\caption{{共享单车数据中 FISTA 绝对值最大的 10 个特征}}
\begin{{tabular}}{{lp{{8.8cm}}r}}
\toprule
算法 & 特征 & 系数 \\
\midrule
{make_feature_rows(OUT_DIR / "selected_features_real_bike_sharing.csv", "FISTA", 10)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{葡萄酒质量数据}}
葡萄酒质量数据的目标是预测葡萄酒质量评分。其特征为化学测试指标及其二次、交互项。
该数据集的信号较弱，所有优秀算法的测试均方误差接近；FISTA、光滑化 L-BFGS、ADMM 的测试误差差异很小。

{figure_triplet("real_wine_quality")}

葡萄酒质量数据上 FISTA 的目标差最低，光滑化 L-BFGS 的测试均方误差非常接近但非零变量更多。
FISTA、光滑化 L-BFGS、ADMM 的测试误差分别为
{metric("real_wine_quality", "FISTA", "test_mse")}、{metric("real_wine_quality", "SmoothedLBFGS", "test_mse")}、
{metric("real_wine_quality", "ADMM", "test_mse")}；三者差异很小。
从特征选择看，酒精度、挥发酸、密度、二氧化硫相关变量以及二次项、交互项被频繁选中。
由于入模特征包含大量构造项，这些结果更适合解释为“与质量评分相关的构造特征线索”，而不能直接解释为单一化学指标的因果效应。

\begin{{table}}[H]
\centering
\caption{{葡萄酒质量数据中 FISTA 绝对值最大的 10 个特征}}
\begin{{tabular}}{{lp{{8.8cm}}r}}
\toprule
算法 & 特征 & 系数 \\
\midrule
{make_feature_rows(OUT_DIR / "selected_features_real_wine_quality.csv", "FISTA", 10)}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{ADMM 参数敏感性}}
ADMM 需要选择罚参数 $\rho$。图 \ref{{fig:rho}} 在 S1 上比较不同 $\rho$ 的目标函数曲线。
过小的 $\rho$ 会导致原始约束 $x=z$ 收敛慢；过大的 $\rho$ 会使对偶残差和阈值步不平衡。
本图只展示目标函数变化；原始残差与对偶残差在程序中用于停止判断和诊断。
在本实验的 S1 示例中，中等量级的 $\rho$ 更稳定。

{figure_single(FIG_DIR / "admm_rho_sensitivity_synthetic_gaussian_seed0.png", "ADMM 在不同 $\\rho$ 下的目标函数曲线。\\label{fig:rho}")}

\section{{局限性与可扩展实验}}
本实验的目标是形成一套清晰、可复现的课程项目比较，而不是穷尽所有统计场景。主要局限如下：
\begin{{enumerate}}
  \item 正则参数网格较粗，且有 {min_lambda_ratio_hits} 个数据集/seed 的验证最优值落在最小候选比例上，说明部分任务可能受益于更小 $\lambda$ 或二阶段细网格搜索。
  \item 合成数据重复 {synthetic_seed_count} 个 seed，能够反映基本稳定性，但若要报告置信区间，可以扩展到 10--20 个 seed，并系统改变样本量、维度、稀疏度、相关系数和信噪比。
  \item 真实数据各使用一次固定划分；共享单车按时间顺序划分，葡萄酒使用固定随机打乱后划分。更严格的泛化评估可采用 rolling-origin 验证或多次重复划分。
  \item $\lambda$ 按验证集预测误差选择，因此更偏向预测性能；若研究支撑集恢复，应另设以稀疏性或支撑恢复为目标的参数选择准则。
  \item 光滑化 L-BFGS 求解的是替代目标，适合作为第六章光滑化思想的比较对象，但不能与精确 $\ell_1$ 近端算法在稀疏性上作完全同口径结论。
\end{{enumerate}}

\section{{结论}}
综合合成数据和两个真实数据集，可以得到如下结论：
\begin{{enumerate}}
  \item \textbf{{FISTA 是最稳妥的主算法。}}它在优化精度上最稳定，近端残差通常最小或接近最小，测试误差也通常接近最优，并且实现简单。
  \item \textbf{{坐标下降法是强基线。}}在共享单车数据上测试均方误差最低，在合成数据上也接近 FISTA；但逐坐标循环的时间表现会受特征规模和实现方式影响。
  \item \textbf{{ADMM 的理论解释清楚。}}它直接对应增广拉格朗日和变量分裂，适合展示第七章与第八章的联系，但参数 $\rho$ 会影响收敛速度。
  \item \textbf{{次梯度法适合作为理论基线，不适合作为高效求解器。}}它的残差、目标差和支撑恢复 F1 均明显落后。
  \item \textbf{{光滑化 L-BFGS 速度快但稀疏性弱。}}光滑化破坏了 $\ell_1$ 正则的精确阈值效果，因此非零变量数偏多，更适合作为光滑替代问题的对照方法。
\end{{enumerate}}

本实验说明，在 LASSO 这类 ``光滑损失 + 非光滑正则'' 的复合优化问题中，
利用邻近算子的 ISTA/FISTA、分块坐标下降和 ADMM 往往比直接次梯度法更有效。
真实数据上的结果也表明，LASSO 不仅是一个预测模型，还可以提供变量筛选和解释分析的线索。

\appendix
\section{{复现实验文件}}
正式结果以 \texttt{{outputs\_bike\_wine}} 目录为准；项目中其他 \texttt{{outputs}} 或 \texttt{{outputs\_smoke}} 目录属于历史输出或测试输出，不作为本文结论依据。
首次运行真实数据实验会将 UCI 原始压缩包缓存到 \texttt{{data/uci}}，离线复现时需要保留这些缓存文件。
主要输出文件如下：
\begin{{itemize}}
  \item \texttt{{lasso\_experiment.py}}：实验主脚本。
  \item \texttt{{generate\_latex\_report.py}}：根据实验输出生成中文 LaTeX 报告。
  \item \texttt{{requirements.txt}}：Python 依赖列表。
  \item \texttt{{outputs\_bike\_wine/results\_summary.csv}}：最终结果总表。
  \item \texttt{{outputs\_bike\_wine/traces.csv}}：所有收敛轨迹。
  \item \texttt{{outputs\_bike\_wine/selected\_features\_real\_bike\_sharing.csv}}：共享单车数据特征选择结果。
  \item \texttt{{outputs\_bike\_wine/selected\_features\_real\_wine\_quality.csv}}：葡萄酒质量数据特征选择结果。
  \item \texttt{{report.tex}} 与 \texttt{{report.pdf}}：本文的 LaTeX 源码和 PDF。
\end{{itemize}}

\end{{document}}
"""
    REPORT_TEX.write_text(tex, encoding="utf-8")
    print(f"Wrote {REPORT_TEX}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the Chinese LaTeX report from experiment outputs.")
    parser.add_argument("--output-dir", default=str(OUT_DIR), help="Directory containing results_summary.csv and figures.")
    parser.add_argument("--report-tex", default=str(REPORT_TEX), help="Path of the LaTeX report to write.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(Path(args.output_dir), Path(args.report_tex))
