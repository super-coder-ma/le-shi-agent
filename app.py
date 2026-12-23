"""《乐师百事通》Web 界面：python app.py  →  http://127.0.0.1:7860

两个页签：
- 智能问答：对话式调用 6 个工具（知识库检索 / 场所 / 时间 / 录取数据 / 专业分群 / 分数预测）
- 数据洞察：直接查看历年录取数据的分析结论、图表与机器学习模型报告
"""
import os
import re

import gradio as gr

import tools as tool_mod
from agent import Agent, AgentError
from config import API_KEY, BASE_URL, MAX_ROUNDS, MODEL

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "output", "figures")

# 工具返回里的「相关图表：output/figures/xxx.png」，前端据此把图片展示出来
_FIG_RE = re.compile(r"output[/\\]figures[/\\]([\w\-\u4e00-\u9fff]+\.png)")


def load_system_prompt() -> str:
    with open(os.path.join(BASE_DIR, "system_prompt.txt"), encoding="utf-8") as f:
        template = f.read()
    return template.replace("{TOOLS}", tool_mod.describe_tools())


def build_agent() -> Agent:
    return Agent(API_KEY, BASE_URL, MODEL, tool_mod.TOOLS, load_system_prompt(), max_rounds=MAX_ROUNDS)


try:
    agent = build_agent()
    _init_error = None
except AgentError as e:
    agent = None
    _init_error = str(e)


# ---------------- 图表收集 ----------------
def collect_figures(texts) -> list:
    """从工具返回文本里提取图表路径（去重、保持顺序、只保留真实存在的文件）。"""
    seen, out = set(), []
    for t in texts:
        for name in _FIG_RE.findall(t or ""):
            if name in seen:
                continue
            seen.add(name)
            p = os.path.join(FIG_DIR, name)
            if os.path.exists(p):
                out.append(p)
    return out


def all_figures() -> list:
    if not os.path.isdir(FIG_DIR):
        return []
    return sorted(
        os.path.join(FIG_DIR, f) for f in os.listdir(FIG_DIR) if f.lower().endswith(".png")
    )


def _format_trace(trace) -> str:
    if not trace:
        return ""
    lines = ["\n\n---\n<details><summary>🔧 查看工具调用过程</summary>\n"]
    for i, t in enumerate(trace, 1):
        args = "，".join(f"{k}={v!r}" for k, v in (t["args"] or {}).items()) or "无参数"
        mark = "✅" if t["ok"] else "⚠️"
        preview = t["result"].replace("\n", " ")
        if len(preview) > 160:
            preview = preview[:160] + "…"
        lines.append(f"\n**{i}. {t['name']}**（{args}）{mark}\n\n> {preview}\n")
    lines.append("\n</details>\n")
    return "".join(lines)


def respond(message, history, show_trace):
    """返回 (对话历史, 清空的输入框, 本轮相关图表)。"""
    history = list(history or [])
    if not (message or "").strip():
        return history, "", gr.update()
    history.append({"role": "user", "content": message})

    figs = []
    if agent is None:
        answer = f"⚠️ 智能体未初始化：{_init_error}"
    else:
        trace = []
        try:
            answer = agent.chat(message, history[:-1], trace=trace)
            figs = collect_figures(t["result"] for t in trace)
            if show_trace:
                answer += _format_trace(trace)
        except AgentError as e:
            answer = f"⚠️ {e}"
        except Exception as e:  # 兜底，避免界面直接崩掉
            answer = f"⚠️ 出错了：{type(e).__name__}: {e}"

    history.append({"role": "assistant", "content": answer})
    # 注意：必须同时给出 visible，只传 value 时 Gallery 会沿用初始的 visible=False，
    # 结果就是「后端返回了图表但界面不显示」
    return history, "", gr.update(value=figs or None, visible=bool(figs))


def use_example(text):
    return text


def _read_md(rel_path: str) -> str:
    p = os.path.join(BASE_DIR, rel_path)
    if not os.path.exists(p):
        return f"⚠️ 未找到 `{rel_path}`，请先运行对应的分析脚本。"
    with open(p, encoding="utf-8") as f:
        return f.read()


# ---------------- 状态与指标 ----------------
def _status_items():
    """收集各项就绪状态，返回 (是否就绪, 文案) 列表，供头部徽章展示。"""
    items = []
    try:
        idx = tool_mod._get_index()
        items.append((True, f"知识库 {len(idx.docs)} 片段"))
    except Exception:  # noqa: BLE001
        items.append((False, "知识库未就绪"))

    try:
        df = tool_mod._get_admission()
        items.append((True, f"录取数据 {len(df)} 条"))
    except Exception:  # noqa: BLE001
        items.append((False, "录取数据缺失"))

    items.append((os.path.exists(tool_mod.MODEL_PATH), "预测模型"))
    items.append((True, f"{len(tool_mod.TOOLS)} 个工具"))
    return items


def check_status() -> str:
    """启动时自检：知识库、录取数据、模型是否就绪。"""
    return " ｜ ".join(("✅ " if ok else "⚠️ ") + text for ok, text in _status_items())


def metrics_html() -> str:
    """数据洞察页顶部的指标卡，数值全部从真实数据/模型文件读取，不硬编码。"""
    cards = []
    try:
        df = tool_mod._get_admission()
        cards += [
            ("录取记录", f"{len(df):,}", "条 · 清洗后"),
            ("覆盖专业", str(df["major"].nunique()), "个"),
            ("覆盖省份", str(df["province"].nunique()), "个省级行政区"),
            ("数据年份", f"{df['year'].min()}—{df['year'].max()}", "年"),
        ]
    except Exception:  # noqa: BLE001
        cards.append(("录取数据", "未就绪", "运行 fetch_admission.py 与 analysis.clean"))

    try:
        import joblib

        m = joblib.load(tool_mod.MODEL_PATH)
        cards.append(("预测误差 MAE", f"{m['mae']:.2f}", f"分 · {m['model_name']}"))
    except Exception:  # noqa: BLE001
        cards.append(("预测模型", "未就绪", "运行 analysis.model"))

    try:
        cl = tool_mod._get_clusters()
        hot = int((cl["类别"] == "热门").sum())
        cards.append(("聚类专业", f"{hot}/{len(cl)}", "热门 / 全部"))
    except Exception:  # noqa: BLE001
        pass

    cells = "".join(
        f'<div class="ls-metric"><div class="ls-metric-value{" ls-metric-value-sm" if len(str(v)) > 6 else ""}">{v}</div>'
        f'<div class="ls-metric-label">{k}</div>'
        f'<div class="ls-metric-sub">{s}</div></div>'
        for k, v, s in cards
    )
    return f'<div class="ls-metrics">{cells}</div>'


def header_html() -> str:
    badges = "".join(
        f'<span class="ls-badge {"ok" if ok else "warn"}">'
        f'{"●" if ok else "○"} {text}</span>'
        for ok, text in _status_items()
    )
    return f"""
<div class="ls-hero">
  <div class="ls-hero-main">
    <div class="ls-logo">🎓</div>
    <div>
      <h1 class="ls-title">乐师百事通</h1>
      <p class="ls-subtitle">乐山师范学院校园服务智能体 · 教务咨询 · 办事流程 · 校园导航 · 录取数据洞察</p>
    </div>
  </div>
  <div class="ls-badges">{badges}</div>
</div>
"""


def tools_html() -> str:
    """工具能力卡片：让用户一眼看出智能体有哪些能力。"""
    items = [
        ("📚", "知识库检索", "教务规定、办事流程、校园生活", "search_knowledge"),
        ("📍", "校园场所", "两校区楼栋位置与开放时间", "get_campus_spot"),
        ("🕒", "当前时间", "日期、星期与时刻", "get_current_time"),
        ("📊", "录取数据查询", "历年各专业录取分数统计", "query_admission"),
        ("🔥", "专业冷热度", "KMeans 聚类分群结果", "get_major_heat"),
        ("🔮", "分数预测", "随机森林回归预测录取分", "predict_admission_score"),
    ]
    cells = "".join(
        f'<div class="ls-tool"><span class="ls-tool-icon">{i}</span>'
        f'<div><div class="ls-tool-name">{n}</div>'
        f'<div class="ls-tool-desc">{d}</div>'
        f'<code class="ls-tool-code">{c}</code></div></div>'
        for i, n, d, c in items
    )
    return f'<div class="ls-tools">{cells}</div>'


WELCOME = (
    "你好！我是**乐师百事通** 👋\n\n"
    "我可以帮你查办事流程、问教务问题、找校园场所，"
    "也能查历年录取数据、看专业冷热度、预测录取分数。\n\n"
    "**🏫 校园咨询**\n"
    "- 学生证丢了怎么补办？\n"
    "- 补考和重修是怎么规定的？\n"
    "- 图书馆在哪？食堂几点开饭？\n\n"
    "**📈 数据洞察**\n"
    "- 哪些专业比较热门？\n"
    "- 汉语言文学历年录取分数大概多少？\n"
    "- 预测计算机科学与技术 2027 年在四川的录取分数\n\n"
    "直接点下方的示例问题，或者自己输入都可以。"
)

# 分两组展示，示例按钮按组排布
EXAMPLE_GROUPS = [
    ("🏫 校园咨询", [
        "学生证丢了怎么补办？",
        "补考和重修是怎么规定的？",
        "请假三天以上要找谁审批？",
    ]),
    ("📈 数据洞察", [
        "哪些专业比较热门？",
        "汉语言文学历年录取分数大概多少？",
        "预测计算机2027年四川录取分",
    ]),
]

CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; }
footer { display: none !important; }

/* ---------- 头部 ---------- */
/* 渐变用固定色值而非主题变量：--color-accent 在深色模式下取值不同，渐变会一半绿一半灰 */
.ls-hero {
  background: linear-gradient(135deg, #0f766e 0%, #0d9488 45%, #14b8a6 100%);
  border-radius: 16px;
  padding: 22px 26px 18px;
  color: #fff;
  box-shadow: 0 6px 20px -6px rgba(13, 148, 136, 0.4);
}
.ls-hero-main { display: flex; align-items: center; gap: 16px; }
.ls-logo {
  font-size: 38px; line-height: 1;
  background: rgba(255, 255, 255, 0.18);
  border-radius: 14px; padding: 10px 12px;
  backdrop-filter: blur(4px);
}
.ls-title { margin: 0 !important; font-size: 26px !important; font-weight: 700; color: #fff !important; }
.ls-subtitle { margin: 4px 0 0 !important; font-size: 13.5px; color: rgba(255, 255, 255, 0.9) !important; }
.ls-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.ls-badge {
  font-size: 12px; padding: 4px 11px; border-radius: 999px;
  background: rgba(255, 255, 255, 0.18); color: #fff;
  border: 1px solid rgba(255, 255, 255, 0.28);
}
.ls-badge.warn { background: rgba(251, 191, 36, 0.28); border-color: rgba(251, 191, 36, 0.5); }

/* ---------- 指标卡 ---------- */
.ls-metrics {
  display: grid; gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  margin: 4px 0 8px;
}
.ls-metric {
  background: var(--background-fill-primary);
  border: 1px solid var(--border-color-primary);
  border-radius: 12px; padding: 14px 16px;
  border-left: 3px solid #14b8a6;
}
.ls-metric-value { font-size: 22px; font-weight: 700; color: var(--body-text-color); line-height: 1.25; }
/* 「2017—2023」这类较长取值缩小一号，避免在窄卡片里折行 */
.ls-metric-value-sm { font-size: 18px; }
.ls-metric-label { font-size: 13px; color: var(--body-text-color); margin-top: 2px; font-weight: 600; }
.ls-metric-sub { font-size: 11.5px; color: var(--body-text-color-subdued); margin-top: 3px; }

/* ---------- 工具能力卡 ---------- */
.ls-tools {
  display: grid; gap: 10px;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
}
.ls-tool {
  display: flex; gap: 12px; align-items: flex-start;
  background: var(--background-fill-primary);
  border: 1px solid var(--border-color-primary);
  border-radius: 12px; padding: 12px 14px;
}
.ls-tool-icon { font-size: 22px; line-height: 1.2; }
.ls-tool-name { font-size: 14px; font-weight: 600; color: var(--body-text-color); }
.ls-tool-desc { font-size: 12px; color: var(--body-text-color-subdued); margin-top: 2px; }
.ls-tool-code {
  display: inline-block; margin-top: 5px;
  font-size: 11px; padding: 1px 7px; border-radius: 5px;
  background: var(--background-fill-secondary);
  color: var(--body-text-color-subdued);
}

/* ---------- 分区标题 ---------- */
.ls-section {
  font-size: 13px; font-weight: 600; color: var(--body-text-color-subdued);
  letter-spacing: 0.04em; margin: 6px 0 2px;
}

/* ---------- 示例问题按钮：做成胶囊 ---------- */
.ls-examples button {
  border-radius: 999px !important;
  font-size: 13px !important;
  border: 1px solid var(--border-color-primary) !important;
  background: var(--background-fill-primary) !important;
  transition: all 0.15s ease;
}
.ls-examples button:hover {
  border-color: #14b8a6 !important;
  background: var(--background-fill-secondary) !important;
  transform: translateY(-1px);
}

/* ---------- 对话区 ---------- */
#ls-chat { border-radius: 14px !important; }
#ls-chat .message { border-radius: 14px !important; }
#ls-figures { border-radius: 14px !important; }
/* 缩略图默认 object-fit: cover 会把图裁掉一半，改为完整显示 */
#ls-figures img,
#ls-figures .thumbnail-item img { object-fit: contain !important; }
#ls-figures .thumbnail-item { height: auto !important; }
"""

THEME = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="teal",
    neutral_hue="slate",
    radius_size="md",
    spacing_size="md",
)

with gr.Blocks(title="乐师百事通", fill_height=True) as demo:
    gr.HTML(header_html())

    with gr.Tabs():
        # ---------- 页签一：智能问答 ----------
        with gr.Tab("💬 智能问答"):
            chatbot = gr.Chatbot(
                value=[{"role": "assistant", "content": WELCOME}],
                label="对话",
                height=460,
                avatar_images=(None, "🎓"),
                placeholder="对话记录会显示在这里",
                elem_id="ls-chat",
            )

            # 图表区：只有当本轮工具返回了相关图表时才显示
            figures = gr.Gallery(
                label="📊 相关图表",
                columns=2,
                height=340,
                visible=False,
                show_label=True,
                elem_id="ls-figures",
            )

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="输入你的问题，回车发送…",
                    show_label=False,
                    scale=8,
                    autofocus=True,
                    max_lines=6,
                )
                send = gr.Button("发送", variant="primary", scale=1)
                clear = gr.Button("清空", scale=1)

            show_trace = gr.Checkbox(value=True, label="显示工具调用过程")

            for group_name, questions in EXAMPLE_GROUPS:
                gr.HTML(f'<div class="ls-section">{group_name}</div>')
                with gr.Row(elem_classes="ls-examples"):
                    for ex in questions:
                        b = gr.Button(ex, size="sm")
                        b.click(use_example, b, msg)

        # ---------- 页签二：数据洞察 ----------
        with gr.Tab("📊 数据洞察"):
            gr.Markdown(
                "基于乐山师范学院本科招生信息网公开的历年录取数据，"
                "由 `analysis/` 下的脚本自动生成。"
            )
            gr.HTML(metrics_html())

            with gr.Accordion("📈 探索性分析结论", open=True):
                gr.Markdown(_read_md(os.path.join("output", "eda_findings.md")))
            with gr.Accordion("🤖 机器学习模型报告", open=False):
                gr.Markdown(_read_md(os.path.join("output", "model_report.md")))
            with gr.Accordion("🖼️ 全部图表", open=True):
                gr.Gallery(value=all_figures(), columns=2, height=640, show_label=False)

        # ---------- 页签三：能力说明 ----------
        with gr.Tab("🛠️ 能力说明"):
            gr.Markdown("### 智能体可调用的工具\n每次提问，智能体先判断需要哪些工具，再逐步调用并消化结果。")
            gr.HTML(tools_html())
            gr.Markdown(
                "### 工作方式\n"
                "1. **判断**：分析问题是否需要工具，涉及学校具体事务时必须检索，不凭印象回答\n"
                "2. **调用**：一次调用一个工具，拿到结果后再决定下一步\n"
                "3. **作答**：以工具返回为唯一依据；查不到就如实说「暂未收录」，不编造\n\n"
                "### 数据来源\n"
                "- 校园知识库：学校教务处、学工在线、后勤、图书馆等官网公开信息\n"
                "- 录取数据：乐山师范学院本科招生信息网历年录取分数统计表\n"
                "- 制度与时间会随学期调整，重要事项请以学校最新通知为准"
            )

    # 状态信息已在头部徽章展示，此处不再重复

    inputs = [msg, chatbot, show_trace]
    outputs = [chatbot, msg, figures]
    msg.submit(respond, inputs, outputs)
    send.click(respond, inputs, outputs)
    clear.click(
        lambda: ([{"role": "assistant", "content": WELCOME}], "", gr.update(value=None, visible=False)),
        None,
        outputs,
    )


def _port_in_use(port: int) -> bool:
    """检测端口是否已被占用。

    Gradio 默认在端口被占时会静默换到下一个端口，用户继续访问旧地址就会
    看到上一个进程留下的旧界面，很难排查，所以这里主动检测并提示。
    """
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", "7860"))
    demo.queue()
    if _port_in_use(PORT):
        print(
            f"\n⚠️ 端口 {PORT} 已被占用，可能是一个旧版本的服务进程。\n"
            f"   请先关闭它（任务管理器结束 python 进程，或改用其他端口：PORT=7870 python app.py），\n"
            f"   否则你打开的会是旧界面。\n"
        )
    demo.launch(inbrowser=True, show_error=True, server_port=PORT, theme=THEME, css=CSS)
