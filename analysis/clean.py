"""录取数据清洗：把采集到的原始表整理成可用于分析和建模的数据集。

用法：python -m analysis.clean        （在项目根目录执行）

清洗内容：
1. 省份名称归一化（原始数据中同一省份有多种写法，如「云南」/「云南省」/「内蒙」/「内蒙古自治区」）
2. 科类归一化，并标注分数口径：普通类为高考文化分，艺术类/体育类为专业成绩，二者不可混用
3. 剔除逻辑异常行（平均分落在最低分与最高分区间之外）
4. 剔除分数口径特殊的行（如按英语单科成绩排序录取的四川英语专业，其分数为英语单科分）
5. 专业名称去空格、统一括号

输出：data/admission/admission_clean.csv 与 cleaning_report.txt
"""
import os
import re

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "admission", "admission_raw.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "admission", "admission_clean.csv")
REPORT_PATH = os.path.join(BASE_DIR, "data", "admission", "cleaning_report.txt")

# 省份归一化：统一为标准简称
PROVINCE_MAP = {
    "北京": "北京", "天津": "天津", "上海": "上海", "重庆": "重庆",
    "河北": "河北", "河北省": "河北", "山西": "山西", "山西省": "山西",
    "辽宁": "辽宁", "辽宁省": "辽宁", "吉林": "吉林", "吉林省": "吉林",
    "黑龙江": "黑龙江", "黑龙江省": "黑龙江",
    "江苏": "江苏", "江苏省": "江苏", "浙江": "浙江", "浙江省": "浙江",
    "安徽": "安徽", "安徽省": "安徽", "福建": "福建", "福建省": "福建",
    "江西": "江西", "江西省": "江西", "山东": "山东", "山东省": "山东",
    "河南": "河南", "河南省": "河南", "湖北": "湖北", "湖北省": "湖北",
    "湖南": "湖南", "湖南省": "湖南", "广东": "广东", "广东省": "广东",
    "广西": "广西", "广西壮族自治区": "广西",
    "海南": "海南", "海南省": "海南",
    "四川": "四川", "四川省": "四川", "贵州": "贵州", "贵州省": "贵州",
    "云南": "云南", "云南省": "云南", "西藏": "西藏", "西藏自治区": "西藏",
    "陕西": "陕西", "陕西省": "陕西", "甘肃": "甘肃", "甘肃省": "甘肃",
    "青海": "青海", "青海省": "青海",
    "宁夏": "宁夏", "宁夏回族自治区": "宁夏",
    "新疆": "新疆", "新疆维吾尔自治区": "新疆",
    "内蒙": "内蒙古", "内蒙古": "内蒙古", "内蒙古自治区": "内蒙古",
}


def normalize_province(name: str) -> str:
    """省份名称归一化，无法识别时保留原值。"""
    name = str(name).strip()
    return PROVINCE_MAP.get(name, name)


def normalize_category(cat: str, batch: str = "", major: str = "") -> str:
    """科类归一化为大类：普通类 / 艺术类 / 体育类。

    不能只看科类字段——原始数据中部分艺术类专业的科类写作「文理综合」「综合」，
    需结合批次与专业名称共同判断（如 2019 年江苏视觉传达设计、2023 年湖南美术学）。
    """
    text = f"{cat} {batch} {major}"
    # 艺术类专业关键词（部分行的科类字段写作「综合」「文史」，需靠专业名称识别）
    art_keys = [
        "艺术", "美术", "音乐", "书法", "播音", "舞蹈", "设计", "服饰",
        "视觉传达", "动画", "摄影", "表演", "编导", "器乐", "声乐", "环境设计",
    ]
    if any(k in text for k in art_keys):
        return "艺术类"
    if "体育" in text:
        return "体育类"
    return "普通类"


def normalize_subject(cat: str, category_group: str) -> str:
    """普通类内部再细分科类（物理/历史/理工/文史/综合），艺术体育类返回空。"""
    cat = str(cat).strip()
    if category_group != "普通类":
        return ""
    for key in ["物理", "历史", "理工", "文史", "综合"]:
        if key in cat:
            return key
    return "其他"


# 特殊招生批次：分数线口径与普通类不同，单独标注为「特殊招生」参与分析时需注意
SPECIAL_KEYWORDS = ["预科", "残疾", "单招", "对口", "五年一贯制", "职教", "南疆"]


def is_special(batch: str, major: str, category: str) -> bool:
    """判断是否属于预科、残疾单招、对口等特殊招生类型。"""
    text = f"{batch} {major} {category}"
    return any(k in text for k in SPECIAL_KEYWORDS)


def normalize_major(name: str) -> str:
    """专业名称归一化：去空格、全角括号转半角、去除括号内的方向或地区说明。

    例：「汉语言文学（师范类）」→「汉语言文学」，
    「汉语言文学(眉山市)」→「汉语言文学」（2022 年公费师范生按市县定向招生，
    原始数据把定向地区写进了专业名，若不归一化会被当成几十个不同专业）。
    原始名称保留在 major_detail 字段中供追溯。
    """
    name = str(name).strip()
    name = name.replace("（", "(").replace("）", ")")
    name = re.sub(r"\s+", "", name)
    # 去掉括号及其中的说明（师范类、公费师范生、器乐、声乐、定向市县等）
    base = re.sub(r"\([^)]*\)?", "", name)
    # 个别数据括号未闭合，残留尾部碎片一并清理
    base = re.sub(r"\([^)]*$", "", base)
    return base.strip() or name


def clean(df: pd.DataFrame):
    """执行清洗，返回 (清洗后的 DataFrame, 清洗报告字符串列表)。"""
    report = []
    n0 = len(df)
    report.append(f"原始记录数：{n0}")

    df = df.copy()

    # 1. 省份归一化
    df["province_raw"] = df["province"]
    df["province"] = df["province"].map(normalize_province)
    n_prov_raw = df["province_raw"].nunique()
    n_prov = df["province"].nunique()
    report.append(f"省份归一化：{n_prov_raw} 种写法 → {n_prov} 个省级行政区")

    # 2. 科类与分数口径
    df["category_raw"] = df["category"]
    df["category_group"] = [
        normalize_category(c, b, m)
        for c, b, m in zip(df["category"], df["batch"], df["major"])
    ]
    df["subject"] = [
        normalize_subject(c, g) for c, g in zip(df["category"], df["category_group"])
    ]
    # 艺术类/体育类录取的是专业成绩，与普通类文化分不可混用
    df["score_type"] = df["category_group"].map(
        lambda g: "专业成绩" if g in ("艺术类", "体育类") else "文化成绩"
    )
    report.append(
        "分数口径标注："
        + "，".join(
            f"{k} {v} 条（{df[df['category_group'] == k]['score_type'].iloc[0]}）"
            for k, v in df["category_group"].value_counts().items()
        )
    )

    # 2b. 标注特殊招生类型（预科、残疾单招、对口等），其分数线口径与普通类不同
    df["is_special"] = [
        is_special(b, m, c) for b, m, c in zip(df["batch"], df["major"], df["category"])
    ]
    n_special_adm = int(df["is_special"].sum())
    report.append(f"标注特殊招生记录（预科/残疾单招/对口等）：{n_special_adm} 条")

    # 2c. 标注分数制式：部分省份在特定年份高考总分不是 750 分
    # 江苏 2017—2019 为 480 分制；跨省直接比较绝对分数没有意义
    df["score_scale"] = "750分制"
    df.loc[(df["province"] == "江苏") & (df["year"] <= 2019), "score_scale"] = "480分制"
    n_480 = int((df["score_scale"] == "480分制").sum())
    report.append(f"标注分数制式：江苏 2017—2019 为 480 分制共 {n_480} 条，其余为 750 分制")
    report.append("⚠️ 跨省比较分数无意义（各省总分不同），建模应固定在同一省内")

    # 3. 专业名称归一化
    df["major_detail"] = df["major"].astype(str).str.strip()
    df["major"] = df["major"].map(normalize_major)
    report.append(f"专业名称归一化：{df['major_detail'].nunique()} 种 → {df['major'].nunique()} 个专业")
    report.append("（括号内的师范方向、定向市县、器乐声乐等说明已剥离，原始名称保留在 major_detail）")

    # 4. 分数转数值
    for col in ["max_score", "min_score", "avg_score", "rank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. 剔除分数口径特殊的行（按单科成绩排序录取，分数不是高考总分）
    note_str = df["note"].fillna("").astype(str)
    special = note_str.str.contains("英语|外语|数学成绩排序", regex=True)
    n_special = int(special.sum())
    if n_special:
        df = df[~special]
    report.append(f"剔除按单科成绩排序录取的记录：{n_special} 条")

    # 6. 剔除逻辑异常：平均分应落在 [最低分, 最高分] 区间内
    bad = (
        (df["avg_score"].notna() & df["min_score"].notna() & (df["avg_score"] < df["min_score"] - 0.01))
        | (df["avg_score"].notna() & df["max_score"].notna() & (df["avg_score"] > df["max_score"] + 0.01))
        | (df["max_score"].notna() & df["min_score"].notna() & (df["max_score"] < df["min_score"] - 0.01))
    )
    n_bad = int(bad.sum())
    if n_bad:
        df = df[~bad]
    report.append(f"剔除分数逻辑异常记录：{n_bad} 条")

    # 7. 剔除缺少关键字段的行
    key_missing = df["min_score"].isna() | df["province"].isna() | (df["province"] == "")
    n_missing = int(key_missing.sum())
    if n_missing:
        df = df[~key_missing]
    report.append(f"剔除缺少省份或最低分的记录：{n_missing} 条")

    # 8. 批次缺失用「未知」填充
    df["batch"] = df["batch"].fillna("未知")

    # 9. 派生字段：分差（最高分-最低分，反映专业录取分数的离散程度）
    df["score_range"] = df["max_score"] - df["min_score"]

    df = df.reset_index(drop=True)
    report.append(f"清洗后记录数：{len(df)}（共剔除 {n0 - len(df)} 条）")

    # 输出列
    cols = [
        "year", "province", "batch", "category_group", "subject",
        "major", "major_detail", "max_score", "min_score", "avg_score", "score_range",
        "rank", "score_type", "score_scale", "is_special", "note", "source",
    ]
    return df[cols], report


def main():
    if not os.path.exists(RAW_PATH):
        print(f"❌ 未找到原始数据：{RAW_PATH}\n请先运行：python fetch_admission.py")
        return
    df_raw = pd.read_csv(RAW_PATH)
    df, report = clean(df_raw)

    df.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("# 录取数据清洗报告\n\n")
        f.write(f"输入：{RAW_PATH}\n")
        f.write(f"输出：{CLEAN_PATH}\n\n")
        for line in report:
            f.write(f"- {line}\n")
        f.write("\n## 清洗后各年度记录数\n\n")
        f.write(df["year"].value_counts().sort_index().to_string())
        f.write("\n\n## 分数口径分布\n\n")
        f.write(df.groupby(["score_type", "category_group"])["min_score"].describe().to_string())
        f.write("\n")

    print("\n".join(report))
    print(f"\n✅ 清洗结果 → {CLEAN_PATH}")
    print(f"📄 清洗报告 → {REPORT_PATH}")


if __name__ == "__main__":
    main()
