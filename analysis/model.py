"""录取数据的机器学习建模（scikit-learn）。

用法：python -m analysis.model        （在项目根目录执行）

包含两个任务：
任务一（回归）：预测四川省内某专业某年的录取平均分。
    特征：年份、科类、专业、批次（均为类别型，做 One-Hot 编码）
    注意：绝不能把「最高分」「最低分」作为特征，否则属于特征泄露
          （最低分与平均分相关系数高达 0.957，直接泄漏答案）。
任务二（聚类）：用 KMeans 对专业做无监督分群，识别「热门 / 中等 / 冷门」专业群。

为什么只对四川省建模：各省高考总分不同（江苏 2017—2019 为 480 分制），
跨省混在一起训练会让模型去拟合「省份分数制式差异」而非专业热度规律。
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "admission", "admission_clean.csv")
MODEL_DIR = os.path.join(BASE_DIR, "output", "models")
FIG_DIR = os.path.join(BASE_DIR, "output", "figures")
REPORT_PATH = os.path.join(BASE_DIR, "output", "model_report.md")

RANDOM_STATE = 42
C_MAIN = "#2E6FB7"
C_ACCENT = "#E07B39"


def load():
    if not os.path.exists(CLEAN_PATH):
        raise FileNotFoundError(f"未找到清洗后数据：{CLEAN_PATH}\n请先运行：python -m analysis.clean")
    return pd.read_csv(CLEAN_PATH)


def build_pipeline(model, cat_cols, num_cols):
    """把类别特征 One-Hot 编码、数值特征标准化后接上模型。"""
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    return Pipeline([("pre", pre), ("model", model)])


def regression_task(df, report):
    """任务一：预测四川省内专业录取平均分。"""
    data = df[
        (df["province"] == "四川")
        & (df["score_type"] == "文化成绩")
        & (df["score_scale"] == "750分制")
        & (~df["is_special"])
        & (df["avg_score"].notna())
    ].copy()

    cat_cols = ["subject", "major", "batch"]
    num_cols = ["year"]
    X = data[cat_cols + num_cols]
    y = data["avg_score"]

    report.append(f"## 任务一：预测四川省专业录取平均分（回归）\n")
    report.append(f"- 样本量：{len(data)} 条")
    report.append(f"- 特征：{'、'.join(cat_cols + num_cols)}（类别特征做 One-Hot 编码）")
    report.append(f"- 目标变量：avg_score（录取平均分）")
    report.append(f"- 特征选择说明：刻意排除 max_score / min_score，"
                  f"二者与 avg_score 相关系数达 0.957，作为特征属于答案泄露\n")

    if len(data) < 30:
        report.append("⚠️ 样本量不足，跳过回归建模\n")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    report.append(f"- 训练集 {len(X_train)} 条 / 测试集 {len(X_test)} 条（8:2 划分）\n")

    results = {}
    for name, model in [
        ("线性回归", LinearRegression()),
        ("随机森林", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
    ]:
        pipe = build_pipeline(model, cat_cols, num_cols)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        # 5 折交叉验证，避免单次划分偶然性
        cv = cross_val_score(pipe, X, y, cv=5, scoring="neg_mean_absolute_error")
        results[name] = {
            "pipe": pipe, "mae": mae, "rmse": rmse, "r2": r2,
            "cv_mae": -cv.mean(), "cv_std": cv.std(), "pred": pred,
        }
        report.append(
            f"### {name}\n"
            f"- 测试集 MAE：{mae:.2f} 分\n"
            f"- 测试集 RMSE：{rmse:.2f} 分\n"
            f"- 测试集 R²：{r2:.3f}\n"
            f"- 5 折交叉验证 MAE：{-cv.mean():.2f} ± {cv.std():.2f} 分\n"
        )

    # 基线对比：不做任何建模，直接用训练集均值预测
    baseline = np.full_like(y_test, y_train.mean(), dtype=float)
    b_mae = mean_absolute_error(y_test, baseline)
    report.append(
        f"### 基线对照（用训练集均值直接预测）\n"
        f"- MAE：{b_mae:.2f} 分 —— 模型必须显著优于此值才有意义\n"
    )

    best_name = min(results, key=lambda k: results[k]["mae"])
    best = results[best_name]
    report.append(
        f"**最优模型：{best_name}**，测试集 MAE {best['mae']:.2f} 分，"
        f"相比基线提升 {(b_mae - best['mae']) / b_mae:.1%}\n"
    )

    # 保存最优模型，供智能体工具调用
    import joblib
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "admission_regressor.joblib")
    joblib.dump({"pipeline": best["pipe"], "features": cat_cols + num_cols,
                 "model_name": best_name, "mae": best["mae"]}, model_path)
    report.append(f"模型已保存：`{os.path.relpath(model_path, BASE_DIR)}`\n")
    report.append(
        f"### 模型局限\n"
        f"- R² 仅 {best['r2']:.3f}，说明模型解释了约 {best['r2']:.1%} 的分数波动。"
        f"剩余波动主要来自模型未包含的因素：当年试题难度、省控线变化、"
        f"招生计划增减、考生志愿热度等。\n"
        f"- 特征中缺少「省控线」这一强特征，若能采集到各省历年批次线，模型精度可显著提升。\n"
        f"- 交叉验证 MAE 标准差较大（±{best['cv_std']:.2f}），"
        f"说明模型在不同折上表现不稳定，样本量（{len(data)} 条）偏小是主要原因。\n"
    )

    # 残差图
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.scatter(y_test, best["pred"], color=C_MAIN, alpha=0.6, edgecolor="white")
    lims = [min(y_test.min(), best["pred"].min()) - 5, max(y_test.max(), best["pred"].max()) + 5]
    ax.plot(lims, lims, color="#999", linestyle=":", linewidth=1)
    ax.set_xlabel("真实平均分")
    ax.set_ylabel("预测平均分")
    ax.set_title(f"{best_name}：预测值 vs 真实值")
    ax.grid(True, color="#DDD", linewidth=0.6)

    ax = axes[1]
    resid = y_test - best["pred"]
    ax.hist(resid, bins=25, color=C_ACCENT, alpha=0.75, edgecolor="white")
    ax.axvline(0, color="#333", linestyle="--", linewidth=1)
    ax.set_xlabel("残差（真实 − 预测）")
    ax.set_ylabel("频数")
    ax.set_title(f"残差分布（均值 {resid.mean():.2f}，标准差 {resid.std():.2f}）")
    ax.grid(True, axis="y", color="#DDD", linewidth=0.6)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    p = os.path.join(FIG_DIR, "06_回归模型效果.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    report.append(f"图表：`{os.path.relpath(p, BASE_DIR)}`\n")

    return best_name, best["pipe"], data, cat_cols + num_cols


def cluster_task(df, report):
    """任务二：用 KMeans 对专业分群，识别热门/中等/冷门专业。"""
    data = df[
        (df["province"] == "四川")
        & (df["score_type"] == "文化成绩")
        & (df["score_scale"] == "750分制")
        & (~df["is_special"])
    ].copy()
    # 专科批与本科批的分数线不可比（专科批分数天然低很多），
    # 混在一起聚类只会把专科专业单独切成一类，无法反映真实的专业热度结构
    data = data[~data["batch"].astype(str).str.contains("专科")]

    agg = data.groupby("major").agg(
        平均分均值=("avg_score", "mean"),
        最低分均值=("min_score", "mean"),
        分差均值=("score_range", "mean"),
        记录数=("avg_score", "size"),
    ).query("记录数 >= 3").dropna()

    if len(agg) < 6:
        report.append("⚠️ 专业数量不足，跳过聚类\n")
        return None

    report.append("## 任务二：专业冷热度分群（KMeans 聚类）\n")
    report.append(f"- 参与聚类的专业数：{len(agg)}（要求记录数 ≥ 3）")
    report.append("- 聚类特征：平均分均值、最低分均值、分差均值（标准化后聚类）")
    report.append("- 聚类为无监督学习，不使用分数标签，由算法自行发现专业群结构")
    report.append("- 已剔除专科批记录：专科批分数线天然低于本科批，混在一起会把专科专业"
                  "单独切成一类，反映的是批次制度差异而非专业热度\n")

    feats = ["平均分均值", "最低分均值", "分差均值"]
    X = StandardScaler().fit_transform(agg[feats])

    # 用轮廓系数选择最优簇数
    best_k, best_score, best_model = None, -1, None
    scores = {}
    for k in range(2, min(6, len(agg))):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        s = silhouette_score(X, labels)
        scores[k] = s
        if s > best_score:
            best_k, best_score, best_model = k, s, km
    report.append(
        "各簇数轮廓系数：" + "，".join(f"k={k}: {v:.3f}" for k, v in scores.items())
    )
    report.append(f"- **最优簇数 k={best_k}**（轮廓系数 {best_score:.3f}）\n")

    agg["cluster"] = best_model.labels_
    # 按平均分给簇排序命名
    order = agg.groupby("cluster")["平均分均值"].mean().sort_values(ascending=False).index
    if best_k == 2:
        names = ["热门", "冷门"]
    elif best_k == 3:
        names = ["热门", "中等", "冷门"]
    else:
        names = [f"第{i + 1}群" for i in range(best_k)]
    label_map = {c: n for c, n in zip(order, names)}
    agg["类别"] = agg["cluster"].map(label_map)

    report.append("### 各专业群特征\n")
    report.append("| 类别 | 专业数 | 平均分均值 | 最低分均值 | 分差均值 |")
    report.append("|---|---|---|---|---|")
    for label in names:
        sub = agg[agg["类别"] == label]
        if len(sub) == 0:
            continue
        report.append(
            f"| {label} | {len(sub)} | {sub['平均分均值'].mean():.1f} | "
            f"{sub['最低分均值'].mean():.1f} | {sub['分差均值'].mean():.1f} |"
        )
    report.append("")

    for label in names:
        sub = agg[agg["类别"] == label].sort_values("平均分均值", ascending=False)
        if len(sub) == 0:
            continue
        majors = "、".join(sub.index[:8])
        report.append(f"- **{label}专业**（{len(sub)} 个）：{majors}{'…' if len(sub) > 8 else ''}")
    report.append("")

    # 可视化
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = [C_ACCENT, C_MAIN, "#7A8B99", "#9AA86C", "#B07AA1"]
    for i, label in enumerate(names):
        sub = agg[agg["类别"] == label]
        ax.scatter(sub["最低分均值"], sub["平均分均值"], s=sub["记录数"] * 15,
                   color=colors[i % len(colors)], alpha=0.65, edgecolor="white", label=label)
    ax.set_xlabel("最低分均值")
    ax.set_ylabel("平均分均值")
    ax.set_title(f"四川省专业冷热度聚类（k={best_k}，轮廓系数 {best_score:.3f}）", fontsize=13)
    ax.grid(True, color="#DDD", linewidth=0.6)
    ax.legend(frameon=False, title="专业群")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    p = os.path.join(FIG_DIR, "07_专业聚类.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    report.append(f"图表：`{os.path.relpath(p, BASE_DIR)}`\n")

    # 保存聚类结果，供智能体工具查询专业冷热度
    os.makedirs(MODEL_DIR, exist_ok=True)
    cluster_path = os.path.join(MODEL_DIR, "major_clusters.csv")
    agg_out = agg.reset_index()[["major", "类别", "平均分均值", "最低分均值", "分差均值", "记录数"]]
    agg_out.to_csv(cluster_path, index=False, encoding="utf-8-sig")
    report.append(f"聚类结果已保存：`{os.path.relpath(cluster_path, BASE_DIR)}`\n")

    return agg


def main():
    df = load()
    report = ["# 录取数据机器学习建模报告\n",
              "> 由 `python -m analysis.model` 自动生成。\n"]

    reg = regression_task(df, report)
    cluster_task(df, report)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("\n".join(report))
    print(f"\n📄 建模报告 → {REPORT_PATH}")


if __name__ == "__main__":
    main()
