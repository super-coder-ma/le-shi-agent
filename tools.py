"""智能体可调用的工具集：知识库检索、校园场所查询、当前时间。

检索部分为纯 Python 实现（字符级 BM25），不依赖向量数据库。
"""
import csv
import json
import math
import os
import re
from collections import Counter
from datetime import datetime

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "kb", "kb_index.json")
POI_PATH = os.path.join(BASE_DIR, "data", "campus_poi.csv")
ADMISSION_PATH = os.path.join(BASE_DIR, "data", "admission", "admission_clean.csv")
MODEL_PATH = os.path.join(BASE_DIR, "output", "models", "admission_regressor.joblib")
CLUSTER_PATH = os.path.join(BASE_DIR, "output", "models", "major_clusters.csv")

# 最高分低于该值时，认为知识库没有直接答案（正常命中通常在 15 以上，无关问题约 2~5）
WEAK_SCORE = 8.0

# ---------------- 文本切词（中文按 2-gram，英文数字按单词） ----------------
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
# 片段开头可能带【文档标题】前缀，所以不要求 # 出现在行首
_HEADING_RE = re.compile(r"#{1,6}\s*([^\n]+)")


def tokenize(text: str, heading_boost: int = 1):
    """把文本切成检索用的 token：英文/数字按整词，中文按单字 + 相邻双字组合。

    heading_boost：把 Markdown 标题行的 token 重复多少次，用于提升小节标题的权重，
    让「学生证补办流程」这类标题命中时排到更前。
    """
    text = (text or "").lower()

    def _tokens(s):
        chars = _TOKEN_RE.findall(s)
        toks = list(chars)
        for a, b in zip(chars, chars[1:]):
            if "一" <= a <= "鿿" and "一" <= b <= "鿿":
                toks.append(a + b)
        return toks

    tokens = _tokens(text)
    if heading_boost > 1:
        for h in _HEADING_RE.findall(text):
            tokens += _tokens(h) * (heading_boost - 1)
    return tokens


# ---------------- BM25 索引（懒加载 + 缓存） ----------------
class _BM25Index:
    def __init__(self, ids, docs, metas):
        self.ids, self.docs, self.metas = ids, docs, metas
        self.doc_tokens = [tokenize(d, heading_boost=3) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {
            t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }
        self.tf = [Counter(t) for t in self.doc_tokens]
        # 每个片段的小节标题（去掉 # 号），用于标题命中加分
        self.headings = [
            " ".join(_HEADING_RE.findall(d.lower())) for d in docs
        ]

    def search(self, query, n_results=3, k1=1.5, b=0.75, min_score_ratio=0.25, title_bonus=3.0):
        q_tokens = tokenize(query)
        if not q_tokens or not self.docs:
            return []
        # 查询里连续的中文双字/多字短语，用于标题精确命中加分
        q_bigrams = {t for t in q_tokens if len(t) == 2}
        scores = []
        for i, tf in enumerate(self.tf):
            score, dl = 0.0, self.doc_len[i] or 1
            for t in q_tokens:
                f = tf.get(t)
                if not f:
                    continue
                score += self.idf.get(t, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avg_len))
            if score <= 0:
                continue
            # 标题里完整出现了查询短语（如「学生证」「补办」）时额外加分
            hit = sum(1 for bg in q_bigrams if bg in self.headings[i])
            score += title_bonus * hit
            scores.append((score, i))
        scores.sort(reverse=True)
        # 过滤掉与最高分差距过大的噪声片段，避免把无关内容塞给模型
        if scores:
            top = scores[0][0]
            scores = [s for s in scores if s[0] >= top * min_score_ratio]
        return scores[:n_results]


_index = None


def _get_index() -> _BM25Index:
    """加载本地索引；未构建时抛出带指引的异常。"""
    global _index
    if _index is None:
        if not os.path.exists(INDEX_PATH):
            raise FileNotFoundError(
                "知识库索引不存在，请先运行：python build_kb.py"
            )
        with open(INDEX_PATH, encoding="utf-8") as f:
            data = json.load(f)
        _index = _BM25Index(data["ids"], data["documents"], data["metadatas"])
    return _index


def reload_index():
    """知识库重建后可手动刷新缓存。"""
    global _index
    _index = None


# ---------------- 工具 1：知识库检索 ----------------
def search_knowledge(query: str, n_results: int = 3) -> str:
    """在学校知识库中检索相关信息，如规章制度、办事流程、校园生活指南等。
    当用户的问题涉及学校具体事务（教务、请假、补办证件、开放时间等）时必须使用本工具。
    参数 query：检索关键词或用户的原问题；n_results：返回片段数量，默认 3。"""
    if not (query or "").strip():
        return "检索关键词为空，请提供具体问题。"
    try:
        index = _get_index()
    except FileNotFoundError as e:
        return str(e)

    n_results = max(1, min(int(n_results or 3), 6))
    hits = index.search(query, n_results=n_results)
    if not hits:
        return "知识库中未找到与该问题相关的内容，请换几个关键词再试，或告知用户「暂未收录」。"

    blocks = []
    for rank, (score, i) in enumerate(hits, 1):
        src = index.metas[i].get("source", "未知来源")
        blocks.append(f"【片段{rank}｜来源：{src}｜相关度 {score:.2f}】\n{index.docs[i]}")

    result = "\n\n---\n\n".join(blocks)
    if hits[0][0] < WEAK_SCORE:
        # 命中分很低说明知识库里其实没有直接答案，提示模型如实告知用户
        result = (
            "⚠️ 注意：知识库中没有直接回答该问题的内容，以下仅为弱相关片段，"
            "请不要据此编造答案，应告知用户「暂未收录」并建议咨询相关部门。\n\n" + result
        )
    return result


# ---------------- 工具 2：校园场所查询 ----------------
def _load_poi():
    with open(POI_PATH, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_campus_spot(keyword: str) -> str:
    """查询校园场所的位置，支持教学楼、食堂、宿舍、办公楼、图书馆等关键词。
    参数 keyword：场所名称或用途关键词（如「图书馆」「吃饭」「盖章」）；传空字符串可列出全部场所。"""
    keyword = (keyword or "").strip()
    try:
        rows = _load_poi()
    except FileNotFoundError:
        return "校园场所数据文件缺失（data/campus_poi.csv）。"

    if not keyword:
        return "\n".join(f"{r['name']}：{r['location']}（{r['note']}）" for r in rows)

    hits = []
    for row in rows:
        haystack = " ".join([row.get("name", ""), row.get("tags", ""), row.get("note", "")])
        if keyword in haystack:
            hits.append(f"{row['name']}：{row['location']}（{row['note']}）")
    if not hits:
        names = "、".join(r["name"] for r in rows)
        return f"未找到与「{keyword}」相关的场所。现有场所：{names}。"
    return "\n".join(hits)


# ---------------- 工具 3：时间与日期 ----------------
def get_current_time() -> str:
    """获取当前日期和时间，用户问"现在几点/今天几号/今天星期几"时使用。"""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S") + "，星期" + "一二三四五六日"[now.weekday()]


# 图表提示：工具把相关图表路径一并返回，前端据此自动展示图片，
# 模型不需要（也不应该）把路径念给用户
_FIG_DIR = os.path.join(BASE_DIR, "output", "figures")
FIGURES = {
    "trend": "01_四川历年分数趋势.png",
    "box": "02_四川热门专业箱线图.png",
    "subject": "03_四川科类对比.png",
    "range": "04_分差分布.png",
    "corr": "05_最低分与平均分关系.png",
    "regression": "06_回归模型效果.png",
    "cluster": "07_专业聚类.png",
}


def _fig_hint(*keys) -> str:
    """生成「相关图表」提示行；图表文件不存在时不返回，避免前端展示空图。"""
    paths = []
    for k in keys:
        name = FIGURES.get(k)
        if name and os.path.exists(os.path.join(_FIG_DIR, name)):
            paths.append(os.path.join("output", "figures", name).replace("\\", "/"))
    return ("\n相关图表：" + "、".join(paths)) if paths else ""


# ---------------- 工具 4：历年录取数据查询 ----------------
_admission_df = None
_cluster_df = None
_regressor = None


def _get_admission():
    """懒加载清洗后的录取数据。"""
    global _admission_df
    if _admission_df is None:
        if not os.path.exists(ADMISSION_PATH):
            raise FileNotFoundError("录取数据不存在，请先运行：python fetch_admission.py 与 python -m analysis.clean")
        _admission_df = pd.read_csv(ADMISSION_PATH)
    return _admission_df


def _get_clusters():
    """懒加载专业聚类结果。"""
    global _cluster_df
    if _cluster_df is None:
        if not os.path.exists(CLUSTER_PATH):
            raise FileNotFoundError("聚类结果不存在，请先运行：python -m analysis.model")
        _cluster_df = pd.read_csv(CLUSTER_PATH)
    return _cluster_df


def query_admission(major: str = "", province: str = "四川", year: int = 0, top_n: int = 8) -> str:
    """查询学校历年各专业录取分数数据（来自本科招生信息网公开数据）。
    当用户问"某专业录取分数""历年分数线""哪个专业分数高""录取数据"时使用。
    参数 major：专业名称关键词，留空则统计全部专业；province：省份，默认四川；
    year：年份，填 0 表示不限年份；top_n：返回条数，默认 8。"""
    try:
        df = _get_admission()
    except FileNotFoundError as e:
        return str(e)

    d = df[(df["score_type"] == "文化成绩") & (~df["is_special"])]
    if province:
        d = d[d["province"].str.contains(province, na=False)]
    if major:
        d = d[d["major"].str.contains(major, na=False)]
    if year:
        d = d[d["year"] == int(year)]
    if d.empty:
        return f"未查到符合条件的录取数据（专业={major or '全部'}，省份={province}，年份={year or '不限'}）。"

    stat = d.groupby("major").agg(
        记录数=("avg_score", "size"),
        平均分=("avg_score", "mean"),
        最低分=("min_score", "mean"),
        最高分=("max_score", "mean"),
    ).sort_values("平均分", ascending=False).head(max(1, min(int(top_n or 8), 30)))

    lines = [f"共 {len(d)} 条记录，按录取平均分从高到低前 {len(stat)} 个专业："]
    for m, r in stat.iterrows():
        lines.append(
            f"- {m}：平均分 {r['平均分']:.1f}，最低分 {r['最低分']:.1f}，"
            f"最高分 {r['最高分']:.1f}（{int(r['记录数'])} 条记录）"
        )
    lines.append(f"数据来源：乐山师范学院本科招生信息网，{d['year'].min()}—{d['year'].max()} 年。")
    return "\n".join(lines) + _fig_hint("box", "trend")


# ---------------- 工具 5：专业冷热度分群 ----------------
def get_major_heat(major: str = "") -> str:
    """查询专业的冷热度分群结果（基于 KMeans 聚类）。
    当用户问"哪些专业热门""这个专业算热门吗""冷门专业有哪些"时使用。
    参数 major：专业名称关键词；留空则返回热门专业排行。"""
    try:
        df = _get_clusters()
    except FileNotFoundError as e:
        return str(e)

    if major:
        hit = df[df["major"].str.contains(major, na=False)]
        if hit.empty:
            names = "、".join(df["major"].head(15))
            return f"未找到与「{major}」相关的专业。可查询的专业：{names}等。"
        lines = []
        for _, r in hit.iterrows():
            lines.append(
                f"{r['major']}：属于「{r['类别']}」专业群，"
                f"历史平均分 {r['平均分均值']:.1f}，最低分 {r['最低分均值']:.1f}，"
                f"分差 {r['分差均值']:.1f}（{int(r['记录数'])} 条记录）"
            )
        return "\n".join(lines) + _fig_hint("cluster")

    hot = df[df["类别"] == "热门"].sort_values("平均分均值", ascending=False)
    cold = df[df["类别"] == "冷门"].sort_values("平均分均值")
    lines = [f"共 {len(df)} 个专业参与聚类（KMeans，四川省本科批数据）。"]
    lines.append(f"\n热门专业（{len(hot)} 个）前 8：")
    for _, r in hot.head(8).iterrows():
        lines.append(f"- {r['major']}（平均分 {r['平均分均值']:.1f}）")
    lines.append(f"\n冷门专业（{len(cold)} 个）前 8：")
    for _, r in cold.head(8).iterrows():
        lines.append(f"- {r['major']}（平均分 {r['平均分均值']:.1f}）")
    return "\n".join(lines) + _fig_hint("cluster")


# ---------------- 工具 6：录取分数预测 ----------------
def predict_admission_score(major: str, subject: str = "理工", year: int = 0, batch: str = "本科二批") -> str:
    """用训练好的机器学习模型预测某专业在四川省的录取平均分。
    当用户问"预测某专业录取分数""某专业大概要多少分"时使用。
    参数 major：专业名称（必填）；subject：科类，可填 理工/文史/物理/历史，默认理工；
    year：预测年份，默认当前年份；batch：批次，默认本科二批。
    注意：模型在四川省数据上训练，预测结果仅适用于四川省，且存在约 9 分的平均误差。"""
    try:
        import joblib
    except ImportError:
        return "缺少 joblib 依赖，请安装 scikit-learn。"

    global _regressor
    if _regressor is None:
        if not os.path.exists(MODEL_PATH):
            return "预测模型不存在，请先运行：python -m analysis.model"
        _regressor = joblib.load(MODEL_PATH)

    if not major or not major.strip():
        return "请提供要预测的专业名称。"

    pipe = _regressor["pipeline"]
    year = int(year) if year else datetime.now().year
    X = pd.DataFrame([{
        "subject": subject,
        "major": major.strip(),
        "batch": batch,
        "year": year,
    }])
    try:
        pred = float(pipe.predict(X)[0])
    except Exception as e:  # noqa: BLE001
        return f"预测失败：{e}"

    # 检查该专业是否在训练数据中出现过，未出现则模型只能依据批次与科类泛化，误差更大
    try:
        df = _get_admission()
        known = df["major"].str.contains(major.strip(), na=False).any()
    except Exception:  # noqa: BLE001
        known = False

    note = "" if known else f"\n⚠️ 「{major}」未在历史数据中出现，模型只能按批次与科类泛化估计，结果仅供参考。"
    return (
        f"预测结果：{major}（{subject}，{batch}，{year} 年）"
        f"四川省录取平均分约为 {pred:.1f} 分。\n"
        f"模型：{_regressor['model_name']}，历史测试集平均误差 {_regressor['mae']:.2f} 分。"
        f"{note}\n"
        f"说明：模型未包含当年试题难度与省控线变化，实际分数会有波动，请以学校官方公布为准。"
        + _fig_hint("regression")
    )


# ---------------- 工具注册表 ----------------
TOOLS = {
    "search_knowledge": search_knowledge,
    "get_campus_spot": get_campus_spot,
    "get_current_time": get_current_time,
    "query_admission": query_admission,
    "get_major_heat": get_major_heat,
    "predict_admission_score": predict_admission_score,
}


def describe_tools() -> str:
    """把工具名与文档字符串整理成提示词片段，供 system prompt 使用。"""
    lines = []
    for i, (name, fn) in enumerate(TOOLS.items(), 1):
        doc = " ".join((fn.__doc__ or "").split())
        lines.append(f"{i}. {name}：{doc}")
    return "\n".join(lines)
