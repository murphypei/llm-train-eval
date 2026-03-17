"""
LLM Judge 评测指标

使用 LLM 对生成内容进行主观/客观评测
"""

import json
import time
from typing import Any, Dict, List, Optional

import requests


def call_vip_llm(
    messages,
    model="Qwen3-235B-A22B",
    max_token=8192,
    temperature=0,
    top_p=0.95,
    top_k=20,
    max_retries=3,
):
    """调用唯品会内部 LLM API（带重试机制）"""
    url = "http://ai-yfb.api.vip.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer e63f0ea5-0b8c-42b1-9fe7-135718705dc6",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_tokens": max_token,
        "stream": False,
        # 关闭思考
        "chat_template_kwargs": {"enable_thinking": False},
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, data=json.dumps(payload), verify=True, timeout=60)
            response.raise_for_status()
            # print("-" * 60)
            # print(response.json())
            # print("-" * 60)
            return response.json().get("choices")[0].get("message").get("content")
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                # 限流，等待后重试
                wait_time = (attempt + 1) * 2
                print(f"  遇到限流，等待 {wait_time}s 后重试...")
                time.sleep(wait_time)
                continue
            print(f"请求失败: {e}")
            return ""
        except requests.exceptions.RequestException as e:
            print(f"请求失败: {e}")
            return ""
        except json.JSONDecodeError as e:
            print(f"JSON 解析失败: {e}")
            return ""
        except Exception as e:
            print(f"LLM 调用失败: {e}")
            return ""

    return ""


class LLMJudgeMetric:
    """
    LLM Judge 评测指标

    使用 LLM 对生成内容进行评分，支持自定义评分维度和 Prompt

    Example:
        >>> metric = LLMJudgeMetric(
        ...     name="relevance",
        ...     criteria="评测生成文案与预设问题的相关性",
        ...     prompt_template="...",
        ...     input_field="input_info",
        ...     output_field="prompt_1_text",
        ...     score_range=(1, 5)
        ... )
        >>> result = metric.measure(data_list)
    """

    def __init__(
        self,
        name: str,
        criteria: str,
        prompt_template: str,
        input_field: str,
        output_field: str,
        score_range: tuple = (1, 5),
        threshold: float = 3.0,
        model: str = "Qwen3-235B-A22B",
        max_samples: Optional[int] = None,
        request_interval: float = 0.0,
    ):
        """
        Args:
            name: 指标名称
            criteria: 评测标准描述
            prompt_template: 评测 Prompt 模板
            input_field: 输入字段名（对应 input_info）
            output_field: 输出字段名（对应生成的文案）
            score_range: 分数范围 (min, max)
            threshold: 及格分数线
            model: 使用的 LLM 模型
            max_samples: 最大评测样本数（None 表示全部）
            request_interval: 请求间隔秒数（用于限流控制，默认0不限制）
        """
        self.name = name
        self.criteria = criteria
        self.prompt_template = prompt_template
        self.input_field = input_field
        self.output_field = output_field
        self.score_range = score_range
        self.threshold = threshold
        self.model = model
        self.max_samples = max_samples
        self.request_interval = request_interval
        self.results: List[Dict] = []

    def measure(self, data_list: List[dict]) -> Dict[str, Any]:
        """
        执行评测

        Args:
            data_list: 数据列表

        Returns:
            评测结果字典
        """
        self.results = []

        # 确定评测样本数
        total = len(data_list)
        if self.max_samples and self.max_samples < total:
            import random

            random.seed(42)
            sample_indices = set(random.sample(range(total), self.max_samples))
            sample_data = [(i, data_list[i]) for i in sample_indices]
        else:
            sample_data = list(enumerate(data_list))

        print(f"\n开始 LLM Judge 评测: {self.name}")
        print(f"评测样本: {len(sample_data)}/{total}")
        print(f"评测标准: {self.criteria}")
        print("-" * 60)

        for idx, item in sample_data:
            # 请求间隔控制（限流）
            if self.request_interval > 0 and idx > 0:
                time.sleep(self.request_interval)

            input_info = self._get_field_value(item, self.input_field)
            output_text = self._get_field_value(item, self.output_field)

            if not output_text:
                result = {
                    "index": idx,
                    "input": str(input_info)[:100] + "..." if len(str(input_info)) > 100 else str(input_info),
                    "output": "",
                    "score": 0,
                    "reason": "输出为空",
                    "passed": False,
                }
            else:
                # 调用 LLM 评测
                score, reason = self._judge(input_info, output_text)
                result = {
                    "index": idx,
                    "input": str(input_info)[:100] + "..." if len(str(input_info)) > 100 else str(input_info),
                    "output": output_text[:100] + "..." if len(str(output_text)) > 100 else output_text,
                    "score": score,
                    "reason": reason,
                    "passed": score >= self.threshold,
                }

            self.results.append(result)

            # 打印进度
            if (len(self.results) % 10 == 0) or (len(self.results) == len(sample_data)):
                print(f"  已评测: {len(self.results)}/{len(sample_data)}")

        return self.get_result()

    def _judge(self, input_info: str, output_text: str) -> tuple:
        """
        调用 LLM 进行评测

        Returns:
            (score, reason)
        """
        try:
            # 构建评测 prompt
            prompt = self.prompt_template.format(
                input_info=input_info,
                output_text=output_text,
                min_score=self.score_range[0],
                max_score=self.score_range[1],
            )

            messages = [
                {
                    "role": "system",
                    "content": "你是一个严谨的评测专家，负责评估AI生成文案的质量。请客观、公正地进行评分。",
                },
                {"role": "user", "content": prompt},
            ]

            # 调用 LLM
            response = call_vip_llm(
                messages=messages,
                model=self.model,
                max_token=512,
                temperature=0.3,  # 低温度确保评分稳定性
            )

            # 解析结果
            return self._parse_response(response)

        except Exception as e:
            return 0, f"评测失败: {str(e)}"

    def _parse_response(self, response: str) -> tuple:
        """
        解析 LLM 响应

        期望格式: JSON {"score": 分数, "reason": "理由"}
        """
        if not response:
            return 0, "LLM 返回为空"

        try:
            # 尝试提取 JSON
            response = response.strip()

            # 处理 markdown 代码块
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()

            result = json.loads(response)
            score = float(result.get("score", 0))
            reason = result.get("reason", "未提供理由")

            # 确保分数在范围内
            min_s, max_s = self.score_range
            score = max(min_s, min(max_s, score))

            return score, reason

        except json.JSONDecodeError:
            # 尝试正则提取
            import re

            score_match = re.search(r'["\']?score["\']?\s*[:=]\s*(\d+(?:\.\d+)?)', response)
            if score_match:
                score = float(score_match.group(1))
                return score, f"解析JSON失败，但从文本中提取到分数: {response[:200]}"
            return 0, f"无法解析响应: {response[:200]}"

        except Exception as e:
            return 0, f"解析错误: {str(e)}, 响应: {response[:200]}"

    def _get_field_value(self, item: dict, field: str) -> Any:
        """获取字段值，支持嵌套路径（点号分隔）"""
        keys = field.split(".")
        value = item
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return None
        return value

    def get_result(self) -> Dict[str, Any]:
        """获取评测结果"""
        if not self.results:
            return {
                "metric_name": self.__name__,
                "criteria": self.criteria,
                "total_count": 0,
                "avg_score": 0,
                "pass_rate": 0,
                "results": [],
            }

        scores = [r["score"] for r in self.results]
        passed = sum(1 for r in self.results if r["passed"])

        return {
            "metric_name": self.__name__,
            "criteria": self.criteria,
            "total_count": len(self.results),
            "score_range": self.score_range,
            "threshold": self.threshold,
            "avg_score": round(sum(scores) / len(scores), 2),
            "min_score": min(scores),
            "max_score": max(scores),
            "pass_rate": round(passed / len(self.results) * 100, 2),
            "passed_count": passed,
            "failed_count": len(self.results) - passed,
            "results": self.results,
        }

    @property
    def __name__(self) -> str:
        return f"LLMJudge({self.name})"


if __name__ == "__main__":
    messages = [{"role": "user", "content": "请用中文介绍一下你自己。"}]
    print(call_vip_llm(messages))
