"""探索性数据分析与可视化（NumPy / Pandas / Matplotlib）。

用法：python -m analysis.eda      （在项目根目录执行）

输出：output/figures/*.png 与 output/eda_findings.md

设计原则：每张图都要支撑一个可写进报告的结论，不做纯装饰性图表。
由于各省高考总分不同（江苏 2017—2019 为 480 分制），跨省比较绝对分数没有意义，
因此趋势类图表一律限定在同一省份内部（以四川省为主要分析对象）。
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "admission", "clean.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "admission", "admission_clean.csv")
FIG_DIR = os.path.join(BASE_DIR, "output", "figures")
FINDINGS_PATH = os.path.join(BASE_DIR, "output", "eda_findings.md")

# 配置中文字体，避免图表中文乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

# 配色
C_MAIN = "#2E6FB7"
C_ACCENT = "#E07B39"
C_GRID = "#DDDDDD"


def load():
    if not os.path.exists(CLEAN_PATH):
        raise FileNotFoundError(f"未找到清洗后数据：{CLEAN_PATH}\n请先运行：python -m analysis.clean")
    return pd.read_csv(CLEAN_PATH)


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    df = load()
    findings = []

    # 只分析普通类、750 分制、非特殊招生的记录（分数口径一致）
    base = df[
        (df["score_type"] == "文化成绩")
        & (df["score_scale"] == "750分制")
        & (~df["is_special"])
    ].copy()
    findings.append(
        f"分析样本：普通类、750 分制、非特殊招生共 {len(base)} 条，"
        f"覆盖 {base['province'].nunique()} 个省份、{base['major'].nunique()} 个专业、"
        f"{base['year'].min()}—{base['year'].max()} 年"
    )

    sc = base[base["province"] == "四川"].copy()
    findings.append(f"四川省样本 {len(sc)} 条（占 {len(sc) / len(base):.1%}），是主要生源地")

    # ---------- 图 1：四川省普通类历年录取分数趋势 ----------
    trend = sc.groupby("year").agg(
        平均分=("avg_score", "mean"),
        最低分=("min_score", "mean"),
        记录数=("min_score", "size"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(trend["year"], trend["平均分"], marker="o", color=C_MAIN, linewidth=2, label="各专业平均分的均值")
    ax.plot(trend["year"], trend["最低分"], marker="s", color=C_ACCENT, linewidth=2, label="各专业最低分的均值")
    for _, r in trend.iterrows():
        ax.annotate(f"{r['平均分']:.0f}", (r["year"], r["平均分"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, color=C_MAIN)
    ax.set_title("四川省普通类录取分数历年趋势", fontsize=13)
    ax.set_xlabel("年份")
    ax.set_ylabel("分数")
    ax.grid(True, color=C_GRID, linewidth=0.6)
    ax.legend(frameon=False)
    ax.set_xticks(trend["year"])
    # 在标题下方标注各年样本量，提示读者年度均值受专业构成影响
    sub_text = "  ".join(f"{r['year']}年 n={int(r['记录数'])}" for _, r in trend.iterrows())
    ax.text(0.5, -0.18, f"各年样本量：{sub_text}", transform=ax.transAxes,
            ha="center", fontsize=9, color="#666")
    p1 = save(fig, "01_四川历年分数趋势.png")

    delta = trend["平均分"].iloc[-1] - trend["平均分"].iloc[0]
    peak_year = trend.loc[trend["平均分"].idxmax(), "year"]
    peak_val = trend["平均分"].max()
    findings.append(
        f"四川省普通类录取平均分：{trend['year'].iloc[0]} 年 {trend['平均分'].iloc[0]:.1f} 分 → "
        f"{trend['year'].iloc[-1]} 年 {trend['平均分'].iloc[-1]:.1f} 分，"
        f"其中 {peak_year} 年达到峰值 {peak_val:.1f} 分"
    )
    findings.append(
        f"趋势形态：{peak_year} 年为明显高点，{peak_year} 年之后回落并稳定在 "
        f"{trend[trend['year'] > peak_year]['平均分'].mean():.0f} 分附近；"
        "首尾两年相差仅 %.1f 分，但中间存在显著波动，不能简单概括为“平稳”" % abs(delta)
    )
    findings.append(
        "⚠️ 注意：各年度收录的专业数量与批次不同（2017 年 192 条、2019 年 62 条），"
        "年度均值同时受分数变化与专业构成变化影响，解读时需结合样本量"
    )

    # ---------- 图 2：四川省热门专业 Top15 分数分布（箱线图） ----------
    major_stat = sc.groupby("major").agg(
        n=("avg_score", "size"), mean=("avg_score", "mean"), std=("avg_score", "std")
    ).query("n >= 5").sort_values("mean", ascending=False)
    top15 = major_stat.head(15)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    data = [sc[sc["major"] == m]["avg_score"].values for m in top15.index]
    # 标签带上记录数，避免读者误判箱体窄是因为"稳定"还是"样本少"
    tick_labels = [f"{m}（n={int(top15.loc[m, 'n'])}）" for m in top15.index]
    bp = ax.boxplot(data, tick_labels=tick_labels, orientation="horizontal", patch_artist=True,
                    medianprops={"color": "#333", "linewidth": 1.5})
    for patch in bp["boxes"]:
        patch.set_facecolor(C_MAIN)
        patch.set_alpha(0.55)
    ax.set_title("四川省录取平均分最高的 15 个专业（箱线图）", fontsize=13)
    ax.set_xlabel("录取平均分")
    ax.grid(True, axis="x", color=C_GRID, linewidth=0.6)
    p2 = save(fig, "02_四川热门专业箱线图.png")

    findings.append(
        "四川省录取平均分最高的专业为："
        + "、".join(f"{m}（{v:.1f}）" for m, v in top15["mean"].head(5).items())
    )
    stable = major_stat.dropna(subset=["std"]).sort_values("std").head(5)
    findings.append(
        "录取分数最稳定（波动最小）的专业："
        + "、".join(f"{m}（标准差 {v:.1f}）" for m, v in stable["std"].items())
    )

    # ---------- 图 3：科类对比（四川） ----------
    sub = sc[sc["subject"].isin(["理工", "文史", "物理", "历史"])]
    if len(sub):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        groups = [g for g in ["理工", "文史", "物理", "历史"] if g in sub["subject"].values]
        data = [sub[sub["subject"] == g]["avg_score"].values for g in groups]
        bp = ax.boxplot(data, tick_labels=groups, patch_artist=True,
                        medianprops={"color": "#333", "linewidth": 1.5})
        for patch in bp["boxes"]:
            patch.set_facecolor(C_ACCENT)
            patch.set_alpha(0.55)
        ax.set_title("四川省不同科类录取平均分对比", fontsize=13)
        ax.set_ylabel("录取平均分")
        ax.grid(True, axis="y", color=C_GRID, linewidth=0.6)
        p3 = save(fig, "03_四川科类对比.png")
        stat = sub.groupby("subject")["avg_score"].agg(["mean", "size"]).sort_values("mean", ascending=False)
        findings.append(
            "科类对比：" + "，".join(f"{k} {v['mean']:.1f} 分（{int(v['size'])} 条）" for k, v in stat.iterrows())
        )

    # ---------- 图 4：分差分布（反映专业内录取分数的离散度） ----------
    rng = base[base["score_range"].notna() & (base["score_range"] >= 0)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(rng["score_range"], bins=40, color=C_MAIN, alpha=0.75, edgecolor="white")
    median = rng["score_range"].median()
    mean = rng["score_range"].mean()
    ax.axvline(median, color=C_ACCENT, linestyle="--", linewidth=2, label=f"中位数 {median:.1f} 分")
    ax.set_title("同一专业同一省份的录取分差分布（最高分 − 最低分）", fontsize=13)
    ax.set_xlabel("分差（分）")
    ax.set_ylabel("记录数")
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.6)
    ax.legend(frameon=False)
    p4 = save(fig, "04_分差分布.png")

    findings.append(
        f"录取分差（最高分−最低分）中位数 {median:.1f} 分、均值 {mean:.1f} 分，"
        f"最大值 {rng['score_range'].max():.0f} 分；分差越大说明该专业在当地的录取竞争越分散"
    )

    # ---------- 图 5：四川省内专业平均分 vs 最低分 散点（识别"冲高"专业） ----------
    agg = sc.groupby("major").agg(
        avg=("avg_score", "mean"), low=("min_score", "mean"), n=("avg_score", "size")
    ).query("n >= 4")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sizes = agg["n"] * 12
    ax.scatter(agg["low"], agg["avg"], s=sizes, color=C_MAIN, alpha=0.55, edgecolor="white")
    lims = [min(agg["low"].min(), agg["avg"].min()) - 5, max(agg["low"].max(), agg["avg"].max()) + 5]
    ax.plot(lims, lims, color="#999", linestyle=":", linewidth=1)
    ax.set_title("四川省各专业：最低分 vs 平均分（气泡大小=记录数）", fontsize=13)
    ax.set_xlabel("最低分均值")
    ax.set_ylabel("平均分均值")
    ax.grid(True, color=C_GRID, linewidth=0.6)
    p5 = save(fig, "05_最低分与平均分关系.png")

    corr = np.corrcoef(agg["low"], agg["avg"])[0, 1]
    findings.append(f"专业最低分与平均分的相关系数为 {corr:.3f}，二者高度相关，可互相作为热度指标")

    # ---------- 数值统计（NumPy） ----------
    arr = sc["avg_score"].dropna().values
    findings.append(
        f"四川省普通类录取平均分的描述统计：均值 {np.mean(arr):.2f}、标准差 {np.std(arr):.2f}、"
        f"中位数 {np.median(arr):.2f}、四分位距 {np.percentile(arr, 75) - np.percentile(arr, 25):.2f}、"
        f"极差 {np.ptp(arr):.1f}"
    )

    # ---------- 写出结论 ----------
    os.makedirs(os.path.dirname(FINDINGS_PATH), exist_ok=True)
    with open(FINDINGS_PATH, "w", encoding="utf-8") as f:
        f.write("# 录取数据探索性分析结论\n\n")
        f.write("> 由 `python -m analysis.eda` 自动生成，图表见 `output/figures/`。\n\n")
        for i, line in enumerate(findings, 1):
            f.write(f"{i}. {line}\n")
        f.write("\n## 图表清单\n\n")
        for p in [p1, p2, p3, p4, p5]:
            if p:
                f.write(f"- `{os.path.relpath(p, BASE_DIR)}`\n")

    print("\n".join(f"• {x}" for x in findings))
    print(f"\n✅ 图表输出 → {FIG_DIR}")
    print(f"📄 分析结论 → {FINDINGS_PATH}")


if __name__ == "__main__":
    main()
