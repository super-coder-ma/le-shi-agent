# -*- coding: utf-8 -*-
"""用真实浏览器操作 Gradio 界面并截图，供作业文档「AI 交互截图」使用。

复用本机已安装的 Edge（channel="msedge"），不需要额外下载浏览器。
截图输出到 output/screenshots/。

截图前会做两件处理，保证一张图里能看到完整交互：
  1. 把对话区的内部滚动容器展开（否则只能截到回答末尾，看不到提问）；
  2. 展开「查看工具调用过程」折叠块（作业要求体现 AI 交互过程）。

用法：
    1. 先启动服务：python app.py
    2. 再运行本脚本：python capture_screens.py
"""

import os
import time

from playwright.sync_api import sync_playwright

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output", "screenshots")
URL = os.environ.get("APP_URL", "http://127.0.0.1:7860")

# (文件名, 提问内容, 图题)
CASES = [
    ("01_首页总览.png", None, "图1 乐师百事通系统首页"),
    ("02_校园问答.png", "学生证丢了怎么补办？", "图2 校园事务问答与工具调用过程"),
    ("03_专业冷热.png", "哪些专业比较热门？", "图3 数据洞察问答并自动返回图表"),
    ("04_录取分数.png", "汉语言文学历年录取分数大概多少？", "图4 历年录取数据查询结果"),
    ("05_分数预测.png", "预测计算机科学与技术2027年在四川的录取分数", "图5 机器学习模型预测录取分数"),
    ("06_拒答兜底.png", "学校有游泳池吗？", "图6 知识库未收录时的如实回答"),
]

# 需要点击页签后截图的页面：(文件名, 页签文字, 图题)
TAB_CASES = [
    ("07_数据洞察页.png", "数据洞察", "图7 数据洞察页：指标卡与分析结论"),
    ("08_能力说明页.png", "能力说明", "图8 能力说明页：六个工具与工作方式"),
]

WIDTH, HEIGHT = 1440, 1200
CHAT = "#ls-chat"

# 展开对话区与图表区的内部滚动容器，让完整内容在整页截图里可见
# （Gallery 默认固定高度会把图裁掉一半）
EXPAND_JS = """
(sel) => {
  let n = 0;
  for (const s of sel.split(',')) {
    const root = document.querySelector(s.trim());
    if (!root) continue;
    const all = [root, ...root.querySelectorAll('*')];
    for (const el of all) {
      const cs = getComputedStyle(el);
      if (cs.overflowY === 'auto' || cs.overflowY === 'scroll' || cs.overflow === 'auto') {
        el.style.overflowY = 'visible';
        el.style.overflow = 'visible';
        n++;
      }
      if (el.style.height && el.style.height !== 'auto') { el.style.height = 'auto'; n++; }
      if (el.style.maxHeight && el.style.maxHeight !== 'none') { el.style.maxHeight = 'none'; n++; }
    }
  }
  return n;
}
"""


def chat_text(page):
    try:
        return page.locator(CHAT).inner_text(timeout=5000)
    except Exception:
        return ""


def wait_stable(page, before_len, timeout=240, need_grow=30):
    """等回答生成完毕：聊天区文本增长后连续两次采样不再变化。"""
    t0 = time.time()
    last, stable = -1, 0
    while time.time() - t0 < timeout:
        cur = len(chat_text(page))
        if cur >= before_len + need_grow and cur == last:
            stable += 1
            if stable >= 2:
                return True
        else:
            stable = 0
        last = cur
        time.sleep(2.5)
    return False


def expand_trace(page):
    """展开「查看工具调用过程」折叠块。"""
    try:
        page.locator(f"{CHAT} summary").filter(has_text="查看工具调用过程").first.click(timeout=5000)
        page.wait_for_timeout(1200)
        return True
    except Exception:
        return False


def clear_chat(page):
    try:
        page.get_by_role("button", name="清空", exact=True).click(timeout=8000)
        page.wait_for_timeout(2000)
        return True
    except Exception as e:
        print("  清空失败：", str(e)[:80])
        return False


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(
            viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=2
        )
        page.goto(URL, wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(4000)

        for fname, question, title in CASES:
            path = os.path.join(OUT_DIR, fname)
            if question:
                before = len(chat_text(page))
                box = page.locator('textarea[placeholder*="输入你的问题"]').first
                box.click()
                box.fill(question)
                page.wait_for_timeout(600)
                box.press("Enter")
                print(f"已发送：{question}")
                ok = wait_stable(page, before)
                print("  回答完成" if ok else "  ⚠️ 等待超时，按当前状态截图")
                page.wait_for_timeout(3500)
                if expand_trace(page):
                    print("  已展开工具调用过程")
            else:
                page.wait_for_timeout(2000)

            n = page.evaluate(EXPAND_JS, f"{CHAT}, #ls-figures")
            page.wait_for_timeout(1500)

            fig_visible = page.locator("#ls-figures").is_visible()
            print(f"  展开 {n} 个容器｜图表区可见：{fig_visible}")

            page.screenshot(path=path, full_page=True)
            print(f"  已截图 {fname}  （{title}）")

            if question:
                clear_chat(page)

        # ---------- 页签页面截图 ----------
        for fname, tab_name, title in TAB_CASES:
            path = os.path.join(OUT_DIR, fname)
            try:
                page.get_by_role("tab", name=tab_name).first.click(timeout=8000)
            except Exception:
                page.locator(f'button[role="tab"]:has-text("{tab_name}")').first.click(timeout=8000)
            page.wait_for_timeout(3000)
            page.evaluate(EXPAND_JS, f"{CHAT}, #ls-figures")
            page.wait_for_timeout(1500)
            page.screenshot(path=path, full_page=True)
            print(f"已截图 {fname}  （{title}）")

        browser.close()
    print("\n全部截图完成，输出目录：", OUT_DIR)


if __name__ == "__main__":
    main()
