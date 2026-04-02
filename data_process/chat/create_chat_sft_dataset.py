"""
生成电商智能客服【闲聊】模块的 SFT 训练数据
数据格式适配项目 train 代码的 messages 格式
"""

import json
import os
import sys
from pathlib import Path

# 将项目根目录加入路径，导入 utils.llm_utils
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.llm_utils import call_gpt


def load_system_prompt() -> str:
    prompt_path = Path(__file__).parent / "system_prompt.txt"
    return prompt_path.read_text(encoding="utf-8").strip()


# 种子用户问题：覆盖日常闲聊、情绪陪伴、生活百科、通用咨询等场景
SEED_USER_INPUTS = [
    "今天心情不太好，工作压力好大啊。",
    "你叫什么名字呀？",
    "帮我推荐一下夏天适合去哪里旅游？",
    "你能帮我开个处方药吗？我头疼好几天了。",
    "最近有什么好看的电影推荐吗？",
    "你感觉人工智能会取代人类吗？",
    "我今天升职了，特别开心！",
    "你会做饭吗？能不能教我做个简单的菜？",
    "帮我查一下某个品牌的官网链接。",
    "你觉得人生的意义是什么？",
]


def build_generator_messages(system_prompt: str, user_input: str) -> list:
    """
    构造调用 GPT-5 的 prompt，让它扮演 AI小唯 生成回复。
    在 prompt 中反复强调 system_prompt 的核心约束，以提高生成质量。
    """
    meta_prompt = f"""你是一名高质量数据标注工程师。请根据下面的【系统提示】，生成一条电商智能客服闲聊场景的对话数据。

## 系统提示（AI小唯的人设）
{system_prompt}

## 当前用户输入
{user_input}

## 请直接输出 AI小唯 的回复内容
要求：
1. 严格遵循系统提示中的角色、语气、红线约束。
2. 回复必须以简短追问结尾，引导用户继续对话。
3. 严禁输出任何网址、链接、域名、网页路径。
4. 回复长度控制在 50-150 字之间。
5. 不使用任何异常开头字符，直接输出纯 Markdown 内容，第一个字符必须是中文或英文字符。
6. 涉及健康/安全/极端情绪时，优先表达关怀并建议寻求专业帮助。
"""
    return [{"role": "user", "content": meta_prompt}]


def generate_dataset(output_path: str, num_samples: int = 10) -> None:
    system_prompt = load_system_prompt()
    records = []

    samples = SEED_USER_INPUTS[:num_samples]

    for idx, user_input in enumerate(samples, 1):
        print(f"[{idx}/{len(samples)}] 正在为问题生成回复: {user_input[:30]}...")
        messages = build_generator_messages(system_prompt, user_input)
        assistant_reply = call_gpt(messages)

        if assistant_reply is None:
            print(f"  -> 生成失败，跳过")
            continue

        # 清洗：去除首尾异常空白和多余换行
        assistant_reply = assistant_reply.strip()
        if not assistant_reply:
            print(f"  -> 生成内容为空，跳过")
            continue

        # 第一次异常字符清洗
        while assistant_reply and assistant_reply[0] in {":", "：", "#", "-", "_", " ", "\n", "`", "*",
        }:
            assistant_reply = assistant_reply[1:]

        record = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": assistant_reply},
            ]
        }
        records.append(record)
        print(f"  -> 生成成功，长度 {len(assistant_reply)} 字符")

    # 保存为 jsonl
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n生成完成！共 {len(records)} 条数据，已保存到 {output_path}")


if __name__ == "__main__":
    # 默认生成 10 条
    output_path = Path(__file__).parent / "chat_sft_dataset.jsonl"
    generate_dataset(str(output_path), num_samples=10)
