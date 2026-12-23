"""采集乐山师范学院历年各专业录取分数数据。

数据来源：乐山师范学院本科招生信息网（zs.lsnu.edu.cn）"历年录取"栏目公开表格。
用途：课程项目《人工智能导论》期末作业的数据分析与机器学习，仅用于教学学习，不作商业用途。

用法：python fetch_admission.py

礼貌采集约定：设置正常浏览器 UA、每次请求间隔 1.5 秒、失败自动重试、不并发。
"""
import csv
import os
import time
from datetime import datetime

import requests
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "data", "admission")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}
DELAY = 1.5  # 请求间隔（秒），避免给学校服务器造成压力

# 年份 -> (页面 URL, 表名说明)
PAGES = {
    2017: ("https://zs.lsnu.edu.cn/info/1070/1383.htm", "2017年各专业录取分数统计表"),
    2019: ("https://zs.lsnu.edu.cn/info/1070/1384.htm", "2019年各专业录取分数统计表"),
    2020: ("https://zs.lsnu.edu.cn/info/1070/1427.htm", "2020年各专业录取分数统计表"),
    2021: ("https://zs.lsnu.edu.cn/info/1070/1489.htm", "2021年各专业录取分数统计表"),
    2022: ("https://zs.lsnu.edu.cn/info/1070/1580.htm", "2022年各专业录取分数统计表"),
    2023: ("https://zs.lsnu.edu.cn/info/1070/1809.htm", "2023年省外各专业录取分数统计表"),
    2024: ("https://zs.lsnu.edu.cn/info/1070/1997.htm", "2024年各省各专业录取情况"),
}

# 2023 年四川省单列一张表，单独采集后合并
EXTRA_2023 = ("https://zs.lsnu.edu.cn/info/1070/1808.htm", "2023年四川省各专业录取分数统计表")

# 表头关键词，用于识别列含义（不同年份列顺序与表头措辞不同）
COL_ALIASES = {
    "province": ["省市", "省份", "录取省份", "地区"],
    "batch": ["批次", "录取批次"],
    "category": ["科类", "类别"],
    "major": ["专业名称", "录取专业", "专业"],
    "max_score": ["最高分", "投档成绩最高录取分数"],
    "min_score": ["最低分", "投档成绩最低录取分数"],
    "avg_score": ["平均分", "投档成绩平均分"],
    "rank": ["位次"],
    "note": ["备注"],
}


def fetch(url, retries=3):
    """带重试的页面抓取。"""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding
            return resp.text
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"   第 {attempt} 次请求失败：{e}")
            if attempt < retries:
                time.sleep(DELAY * attempt)
    raise RuntimeError(f"抓取失败：{url}（{last_err}）")


def parse_table(html, year, source_note):
    """解析页面中的所有数据表格，返回字典列表。

    关键处理：部分年份（如 2023）的省份列使用了合并单元格（rowspan），
    后续行会缺少第一个 <td>，若直接按下标取值会导致整行错位。
    这里按表头列数对数据行做右对齐补位，并对省份做前向填充。
    """
    soup = BeautifulSoup(html, "lxml")
    rows_out = []
    for table in soup.find_all("table"):
        trs = table.find_all("tr")
        if len(trs) < 2:
            continue
        header = [c.get_text(strip=True) for c in trs[0].find_all(["td", "th"])]
        n_cols = len(header)

        # 建立 列下标 -> 字段名 的映射（长别名优先，避免子串误匹配）
        col_map = {}
        used = set()
        for field, aliases in COL_ALIASES.items():
            for alias in sorted(aliases, key=len, reverse=True):
                hit = next(
                    (i for i, text in enumerate(header) if alias in text and i not in used),
                    None,
                )
                if hit is not None:
                    col_map[hit] = field
                    used.add(hit)
                    break
        if len(col_map) < 4:
            continue  # 不是录取数据表

        last_province = ""
        for tr in trs[1:]:
            cells = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
            if not cells or len(cells) < 4:
                continue
            # 省份列合并单元格缺失时，单元格数少于表头，向右对齐补空
            while len(cells) < n_cols:
                cells.insert(0, "")

            rec = {"year": year, "source": source_note}
            for idx, field in col_map.items():
                rec[field] = cells[idx] if idx < len(cells) else ""

            # 省份前向填充（合并单元格的后续行为空）
            if rec.get("province"):
                last_province = rec["province"]
            else:
                rec["province"] = last_province

            if not rec.get("major"):
                continue  # 无专业名的行无效
            rows_out.append(rec)
    return rows_out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_rows = []
    failed = []

    jobs = list(PAGES.items()) + [(2023, EXTRA_2023)]
    for year, (url, note) in jobs:
        print(f"→ 采集 {year} 年：{note}")
        try:
            html = fetch(url)
            rows = parse_table(html, year, note)
            print(f"   解析到 {len(rows)} 条记录")
            all_rows.extend(rows)
        except Exception as e:  # noqa: BLE001
            print(f"   ❌ 跳过：{e}")
            failed.append((year, url, str(e)))
        time.sleep(DELAY)

    if not all_rows:
        print("❌ 未采集到任何数据")
        return

    fields = [
        "year", "province", "batch", "category", "major",
        "max_score", "min_score", "avg_score", "rank", "note", "source",
    ]
    out_path = os.path.join(OUT_DIR, "admission_raw.csv")
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r.get(k, "") for k in fields})

    # 记录数据来源与采集时间，供文档中的"数据合规"说明引用
    meta_path = os.path.join(OUT_DIR, "DATA_SOURCE.md")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("# 录取数据来源说明\n\n")
        f.write(f"- 采集时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("- 数据来源：乐山师范学院本科招生信息网 https://zs.lsnu.edu.cn/lnlq.htm\n")
        f.write("- 数据性质：学校官方公开的历年录取统计信息\n")
        f.write("- 用途：《人工智能导论》课程期末项目的教学学习用途，不作商业用途、不二次分发\n\n")
        f.write("## 各年度数据页面\n\n")
        for year, (url, note) in jobs:
            f.write(f"- {year} 年：{note} — {url}\n")
        if failed:
            f.write("\n## 采集失败的页面\n\n")
            for year, url, err in failed:
                f.write(f"- {year} 年：{url}（{err}）\n")

    print(f"\n✅ 共采集 {len(all_rows)} 条记录 → {out_path}")
    print(f"📄 来源说明 → {meta_path}")
    if failed:
        print(f"⚠️ 有 {len(failed)} 个页面采集失败，详见来源说明文件")


if __name__ == "__main__":
    main()
