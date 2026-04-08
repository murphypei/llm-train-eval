"""
SFT训练数据生成器
LLM扮演User和Assistant，生成多轮对话数据
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.llm_utils import call_gpt


class DialogueGenerator:
    """对话生成器：管理User和Assistant的生成"""

    def __init__(self, system_prompt: str, user_meta_template: str, persona: dict, scenario: dict, max_turns: int = 5):
        self.system_prompt = system_prompt
        self.user_meta_template = user_meta_template
        self.persona = persona
        self.scenario = scenario
        self.max_turns = max_turns

    def _format_user_info(self) -> str:
        """将用户画像格式化为字符串，按字段顺序动态拼接"""
        info_lines = []
        for key, value in self.persona.items():
            # 跳过 id 字段，不放入 prompt
            if key == "id":
                continue
            # 列表类型用逗号拼接
            if isinstance(value, list):
                value_str = ", ".join(str(v) for v in value)
            else:
                value_str = str(value)
            info_lines.append(f"- **{key}**: {value_str}")
        return "\n".join(info_lines)

    def _format_history(self, history: list[dict]) -> str:
        """将对话历史格式化为字符串"""
        if not history:
            return "（对话刚开始）"

        lines = []
        turn = 1
        for i in range(0, len(history), 2):
            user_msg = history[i]["content"] if i < len(history) else ""
            assistant_msg = history[i + 1]["content"] if i + 1 < len(history) else ""
            lines.append(f"第{turn}轮：")
            lines.append(f"  用户：{user_msg}")
            if assistant_msg:
                lines.append(f"  AI小唯：{assistant_msg}")
            turn += 1
        return "\n".join(lines)

    def generate_user_input(self, history: list[dict], is_first: bool = False) -> Optional[str]:
        """
        生成用户输入

        Args:
            history: 当前对话历史
            is_first: 是否是第一轮（需要种子问题）

        Returns:
            用户输入内容，结束对话返回"[END]"，失败返回None
        """
        if is_first:
            # 第一轮：从场景的seed_queries中选择
            return random.choice(self.scenario["seed_queries"])

        # 后续轮次：让LLM根据画像生成
        user_info = self._format_user_info()
        history_str = self._format_history(history)

        # 构建prompt
        current_query = "（请根据上下文生成用户的下一句话）"
        user_prompt = self.user_meta_template.format(
            user_info=user_info, history_dialogue=history_str, current_query=current_query
        )

        user_name = self.persona.get('name') or self.persona.get('id', '用户')
        system_prompt = f"""你是用户{user_name}，正在与电商智能客服AI小唯进行【闲聊】。

**重要约束**：
- 这是【闲聊】场景，不是购物咨询
- **严禁询问商品、价格、优惠、活动、订单、售后等电商问题**
- 可以聊：日常生活、兴趣爱好、情感倾诉、百科知识、时事热点、个人成长等

你的任务：根据上述信息，生成你的下一句话。

要求：
1. 严格符合你的性格特点和说话风格
2. 自然地延续对话，可以追问、换话题或结束
3. 话题必须是闲聊类型，不能涉及购物、商品、优惠、订单
4. 口语化，不要太正式，长度10-50字
5. 如果感觉对话自然结束了，只回复"[END]"
6. 直接输出你说的话，不要加"用户："等前缀
"""

        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]

        reply = call_gpt(messages)
        return self._clean_reply(reply)

    def generate_assistant_reply(self, history: list[dict], user_input: str) -> Optional[str]:
        """
        生成AI小唯的回复

        Args:
            history: 对话历史
            user_input: 当前用户输入

        Returns:
            AI回复内容，失败返回None
        """
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_input})

        reply = call_gpt(messages)
        return self._clean_reply(reply)

    @staticmethod
    def _clean_reply(reply: Optional[str]) -> Optional[str]:
        """清洗回复内容"""
        if reply is None:
            return None

        reply = reply.strip()
        if not reply:
            return None

        # 去除开头的异常字符
        invalid_starts = {":", "：", "#", "-", "_", " ", "\n", "`", "*", ">", "·", "【", "[", "(", "（"}
        while reply and reply[0] in invalid_starts:
            reply = reply[1:].strip()

        # 去除常见前缀
        prefixes = ["用户：", "用户:", "AI小唯：", "AI小唯:", "小唯：", "小唯:"]
        for prefix in prefixes:
            if reply.startswith(prefix):
                reply = reply[len(prefix) :].strip()

        return reply if reply else None

    def generate_conversation(self, conversation_id: str) -> Optional[dict]:
        """
        生成一条完整的多轮对话

        Returns:
            对话数据字典，失败返回None
        """
        history = []
        print(f"  对话 [{conversation_id}]")
        # 打印用户关键信息（如果有name字段则显示name，否则显示id）
        user_display = self.persona.get('name') or self.persona.get('id', '未知用户')
        print(f"  用户：{user_display}")
        print(f"  场景：{self.scenario['name']}")

        for turn in range(self.max_turns):
            # 1. 生成用户输入
            is_first = turn == 0
            user_input = self.generate_user_input(history, is_first)

            if user_input is None:
                print(f"    轮次{turn+1}: 用户生成失败")
                break

            if user_input == "[END]":
                print(f"    轮次{turn+1}: 用户结束对话")
                break

            # 2. 生成AI回复
            assistant_reply = self.generate_assistant_reply(history, user_input)

            if assistant_reply is None:
                print(f"    轮次{turn+1}: AI生成失败")
                break

            # 3. 记录
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": assistant_reply})
            print(f"    轮次{turn+1}: User({len(user_input)}字) -> AI({len(assistant_reply)}字)")

        if len(history) < 2:
            print("  -> 对话太短，舍弃")
            return None

        return {
            "conversation_id": conversation_id,
            "scenario_id": self.scenario["id"],
            "scenario_name": self.scenario["name"],
            "persona": self.persona,
            "turns": len(history) // 2,
            "messages": history,
        }
