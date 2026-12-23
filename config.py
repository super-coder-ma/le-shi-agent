# ========== 在这里填入你的 API 配置 ==========
# 推荐 DeepSeek：注册 https://platform.deepseek.com 获取 API Key
#
# 两种配置方式，任选其一：
#   方式一：直接把密钥填到下面第 11 行的引号里；
#   方式二：不改本文件，改用环境变量提供（推荐，避免密钥随代码外泄）：
#           Windows PowerShell:  $env:DEEPSEEK_API_KEY="sk-你的密钥"
#           Windows CMD:         set DEEPSEEK_API_KEY=sk-你的密钥
#           macOS / Linux:       export DEEPSEEK_API_KEY=sk-你的密钥
import os

API_KEY = (
    os.environ.get("DEEPSEEK_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or ""  # ← 方式一：把密钥填在这里的引号内
)
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

# 智能体最多允许多少轮工具调用（防止死循环）
MAX_ROUNDS = 6
