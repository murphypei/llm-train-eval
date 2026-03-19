# 刷数据专用
import json
import os

import requests


def call_llm_platform_deepseek(messages, max_token=2048, model="DeepSeek-V3"):
    base_url = "http://ai-gateway-offline.api.vip.com"
    url = f"{base_url}/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer 29fde047-d130-4ceb-b719-a9208663bbfd",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "top_p": 0.95,
        "max_tokens": max_token,
        "stream": False,
    }
    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload), verify=True)
        return response.json().get("choices")[0].get("message").get("content")
    except Exception as e:
        print(f"LLM 调用失败: {e}")
        return None


def get_chat_template(base_model_path):
    """
    从模型路径获取 chat template 并渲染为字符串

    Args:
        base_model_path: 模型路径

    Returns:
        渲染后的字符串示例

    Example:
        # messages = [
        #     {"role": "system", "content": "你是一个 helpful 助手"},
        #     {"role": "user", "content": "你好"},
        # ]
        # Output:
        # <|im_start|>system
        # 你是一个 helpful 助手<|im_end|>
        # <|im_start|>user
        # 你好<|im_end|>
        # <|im_start|>assistant
    """
    from jinja2 import Template
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    chat_template = tokenizer.chat_template

    # 示例消息
    messages = [
        {"role": "system", "content": "你是一个 helpful 助手"},
        {"role": "user", "content": "你好"},
    ]

    template = Template(chat_template)
    return template.render(messages=messages, add_generation_prompt=True, tools=None)


def call_gpt(messages):
    url = "http://aigw-ai-content-chatgpt.api.vip.com/v1/chat/completions"
    token = os.getenv("OPENAI_API_KEY")
    if not token:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    req_data = {
        "model": "gpt-5.1",
        "temperature": 1,
        "max_completion_tokens": 4096,
        "messages": messages,
    }

    rsp_data = None
    try:
        rsp = requests.post(url, json=req_data, headers=headers)
        rsp_data = rsp.json()
        return rsp_data["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"GPT-5 调用失败: {e}，返回结果：{rsp_data}")
        return None


if __name__ == "__main__":
    # print(get_chat_template(base_model_path="/apps/dat/file/llm/model/Qwen3-Next-80B-A3B-Instruct/v1"))
    print(call_gpt(messages=[{"role": "user", "content": "请用中文介绍一下你自己。"}]))
