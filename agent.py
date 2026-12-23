"""单智能体核心：LLM 自主决定调用工具还是给出最终答案（ReAct 式工具循环）。

协议：模型每轮只输出一个 JSON 对象
  {"type": "tool",  "name": "工具名", "args": {...}}
  {"type": "final", "answer": "给用户的完整回答"}
"""
import json
import re

from openai import OpenAI


class AgentError(Exception):
    """对外可展示的友好错误。"""


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_action(text: str):
    """从模型输出中提取 JSON 对象，容忍 ```json 代码块和前后多余文字。

    返回 (action_dict 或 None, 错误信息或 None)
    """
    if not text:
        return None, "模型返回内容为空"
    raw = text.strip()
    # 去掉 markdown 代码块围栏
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw), None
    except json.JSONDecodeError:
        pass
    # 兜底：抓取第一个完整的 {...}
    m = _JSON_RE.search(raw)
    if m:
        try:
            return json.loads(m.group(0)), None
        except json.JSONDecodeError as e:
            return None, f"JSON 解析失败：{e}"
    return None, "未在输出中找到 JSON 对象"


class Agent:
    def __init__(self, api_key, base_url, model, tools, system_prompt, max_rounds=6, temperature=0.3):
        if not api_key or api_key.startswith("sk-你的"):
            raise AgentError("API_KEY 未配置，请先在 config.py 中填入有效的密钥。")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60, max_retries=2)
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_rounds = max_rounds
        self.temperature = temperature

    def _build_messages(self, user_input, history):
        messages = [{"role": "system", "content": self.system_prompt}]
        for h in (history or [])[-8:]:
            role, content = h.get("role"), h.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_input})
        return messages

    def _call_model(self, messages, force_json=True):
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature)
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            raise AgentError(f"调用模型接口失败：{e}") from e
        return (resp.choices[0].message.content or "").strip()

    def _run_tool(self, name, args):
        """执行工具，返回 (结果文本, 是否成功)。"""
        fn = self.tools.get(name)
        if fn is None:
            return f"错误：不存在名为 {name} 的工具。可用工具：{', '.join(self.tools)}。", False
        if not isinstance(args, dict):
            return f"错误：工具 {name} 的 args 必须是对象，收到：{args!r}", False
        # 过滤掉模型臆造的多余参数
        import inspect

        try:
            sig = inspect.signature(fn)
            if not any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
                allowed = set(sig.parameters)
                dropped = [k for k in args if k not in allowed]
                args = {k: v for k, v in args.items() if k in allowed}
                if dropped:
                    return (
                        f"错误：工具 {name} 不接受参数 {dropped}，"
                        f"支持的参数：{sorted(allowed)}。请重新调用。",
                        False,
                    )
        except (TypeError, ValueError):
            pass
        try:
            return str(fn(**args)), True
        except TypeError as e:
            return f"工具 {name} 参数错误：{e}", False
        except Exception as e:
            return f"工具 {name} 执行出错：{type(e).__name__}: {e}", False

    def chat(self, user_input, history=None, trace=None):
        """与智能体对话一轮。

        trace: 可选的 list，传入后会记录本轮的工具调用过程，便于前端展示。
        """
        if not (user_input or "").strip():
            return "请先输入你的问题。"

        messages = self._build_messages(user_input, history)
        retry_left = 2  # 模型输出格式不对时，允许纠正的次数

        for _ in range(self.max_rounds):
            text = self._call_model(messages)
            messages.append({"role": "assistant", "content": text})

            action, err = parse_action(text)
            if action is None:
                if retry_left > 0:
                    retry_left -= 1
                    messages.append({
                        "role": "user",
                        "content": f"你的上一条输出无法解析（{err}）。请严格只输出一个 JSON 对象，"
                                   '格式为 {"type":"tool","name":"工具名","args":{}} 或 '
                                   '{"type":"final","answer":"回答"}。',
                    })
                    continue
                return text  # 彻底放弃解析，把原文交给用户

            kind = action.get("type")

            if kind == "final":
                answer = action.get("answer")
                if isinstance(answer, str) and answer.strip():
                    return answer.strip()
                if retry_left > 0:
                    retry_left -= 1
                    messages.append({
                        "role": "user",
                        "content": '你的 type 是 final，但 answer 字段为空。请重新输出完整的 JSON，'
                                   'answer 里放给用户的完整回答。',
                    })
                    continue
                return "（模型没有给出有效回答，请再问一次试试）"

            if kind == "tool":
                name = action.get("name", "")
                args = action.get("args") or {}
                result, ok = self._run_tool(name, args)
                if trace is not None:
                    trace.append({"name": name, "args": args, "ok": ok, "result": result})
                messages.append({
                    "role": "user",
                    "content": f"[工具 {name} 的返回结果]\n{result}\n\n"
                               "请基于以上结果继续：还需要工具就再输出 tool，否则输出 final。",
                })
                continue

            # 未知 type
            if retry_left > 0:
                retry_left -= 1
                messages.append({
                    "role": "user",
                    "content": f'未知的 type：{kind!r}。type 只能是 "tool" 或 "final"，请重新输出。',
                })
                continue
            return "（模型输出格式异常，请换个问法再试）"

        # 轮数用尽：再要一次总结，避免直接报错
        messages.append({
            "role": "user",
            "content": "工具调用次数已达上限，请立刻基于已有信息输出 final 回答，"
                       "不要再调用工具；确实无法回答就说明原因。",
        })
        try:
            text = self._call_model(messages)
            action, _ = parse_action(text)
            if action and isinstance(action.get("answer"), str) and action["answer"].strip():
                return action["answer"].strip()
            return text
        except AgentError:
            return "（工具调用次数已达上限，请换个更简单的问题试试）"
