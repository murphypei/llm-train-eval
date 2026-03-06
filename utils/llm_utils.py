# 刷数据专用
import json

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
