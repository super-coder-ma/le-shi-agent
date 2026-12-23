"""通过 7860 端口的真实 HTTP 接口测试智能体，逐个覆盖 6 个工具。

用法：python test_tools_live.py
"""
import json
import sys

from gradio_client import Client

URL = "http://127.0.0.1:7860"

# (问题, 期望调用的工具, 期望回答里出现的关键词)
CASES = [
    ("学生证丢了怎么补办？", "search_knowledge", ["学生证", "申请"]),
    ("图书馆在哪？几点关门？", "get_campus_spot", ["图书馆"]),
    ("今天几号，星期几？", "get_current_time", ["星期"]),
    ("汉语言文学在四川历年录取分数大概多少？", "query_admission", ["汉语言", "平均分"]),
    ("哪些专业比较热门？", "get_major_heat", ["热门"]),
    ("预测计算机科学与技术2027年在四川的录取分数", "predict_admission_score", ["预测", "分"]),
    # 边界情况：知识库/场所表里没有的东西，必须如实说没有，不能编造
    ("学校有游泳池吗？", None, ["没有", "未收录", "暂未", "未找到", "咨询"]),
]


def extract_tools(answer: str):
    """从「查看工具调用过程」折叠块里解析出调用的工具名。

    折叠块里的格式是 **1. get_current_time**（参数）✅，需要去掉序号前缀。
    """
    names = []
    for line in answer.splitlines():
        s = line.strip()
        if s.startswith("**") and "**（" in s:
            raw = s.split("**")[1]
            # 去掉 "1. " 这类序号前缀
            name = raw.split(". ", 1)[1] if ". " in raw else raw
            names.append(name.strip())
    return names


def main():
    client = Client(URL, verbose=False)
    print(f"已连接 {URL}\n")

    ok_count = 0
    rows = []
    for q, expect_tool, keywords in CASES:
        try:
            # respond(message, history, show_trace) -> (history, msg, figures)
            result = client.predict(q, [], True, api_name="/respond")
        except Exception as e:  # noqa: BLE001
            print(f"❌ {q}\n   调用失败：{type(e).__name__}: {e}\n")
            rows.append((q, "调用失败", "-", "-"))
            continue

        history, cleared, figures = result
        answer = history[-1]["content"] if history else ""
        if isinstance(answer, list):  # Gradio 6 可能返回 [{'text':...}]
            answer = " ".join(str(x.get("text", "")) for x in answer if isinstance(x, dict))
        tools = extract_tools(answer)

        tool_ok = (expect_tool is None) or (expect_tool in tools)
        # keywords 可以是列表，也可以是用 | 分隔的字符串（表示命中任一即可）
        raw_kw = keywords if isinstance(keywords, (list, tuple)) else str(keywords).split("|")
        kw_list = [str(k) for k in raw_kw if str(k)]
        kw_ok = any(k in answer for k in kw_list)
        # 图表：gradio_client 返回的可能是路径列表或 None
        n_fig = len(figures) if isinstance(figures, list) else 0
        good = tool_ok and kw_ok

        ok_count += good
        print(f"{'✅' if good else '❌'} {q}")
        print(f"   调用工具：{tools or '无'}（期望：{expect_tool or '不强制'}）")
        print(f"   关键词命中：{kw_ok}（{kw_list}）｜ 返回图表：{n_fig} 张")
        print(f"   回答：{answer.split('---')[0].strip()[:150]}…\n")
        rows.append((q, "通过" if good else "异常", ",".join(tools) or "无", f"{n_fig}张"))

    print("=" * 60)
    print(f"通过 {ok_count}/{len(CASES)}")
    for q, st, tl, fg in rows:
        print(f"  {st}  {tl:28} {fg:5} {q}")

    return 0 if ok_count == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
