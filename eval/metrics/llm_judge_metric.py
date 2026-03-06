"""
LLM评测指标

基于LLM的主观质量评估
"""

import json
import re
from typing import Dict, Optional
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.resolve()))
from utils.llm_utils import call_office_deepseek


class LLMJudgeMetric(BaseMetric):
    """
    通用LLM评测指标

    使用LLM对文本进行质量评估，返回1-10分

    Example:
        >>> metric = LLMJudgeMetric(
        ...     name="Style Fit",
        ...     criteria="评估是否活泼可爱、元气友好",
        ...     prompt_template="..."
        ... )
        >>> metric.measure(test_case)
    """

    def __init__(
        self,
        name: str,
        criteria: str,
        prompt_template: str,
        model: str = "DeepSeek-V3",
        temperature: float = 0.1,
        threshold: float = 0.7,
    ):
        """
        Args:
            name: 指标名称
            criteria: 评测标准描述
            prompt_template: Prompt模板，可用 {{output}} {{input}} {{context}} 变量
            model: LLM模型名称
            temperature: 温度参数
            threshold: 通过阈值（0-1，对应6-10分）
        """
        self._name = name
        self.criteria = criteria
        self.prompt_template = prompt_template
        self.model = model
        self.temperature = temperature
        self.threshold = threshold
        self.score = 0.0
        self.raw_score = 0  # 原始1-10分
        self.reason = ""
        self.raw_response = ""

    def measure(self, test_case: LLMTestCase, _=None) -> float:
        """执行评测"""
        # 构建prompt
        prompt = self._build_prompt(test_case)

        # 调用LLM
        try:
            response = self._call_llm(prompt)
            self.raw_response = response

            # 解析结果
            result = self._parse_response(response)
            self.raw_score = result.get("score", 0)
            self.score = self.raw_score / 10.0  # 归一化到0-1
            self.reason = result.get("reason", "")

        except Exception as e:
            self.score = 0.0
            self.raw_score = 0
            self.reason = f"评测失败: {str(e)}"
            self.raw_response = str(e)

        return self.score

    def _build_prompt(self, test_case: LLMTestCase) -> str:
        """构建评测prompt"""
        # 准备变量
        context = {
            "output": test_case.actual_output or "",
            "input": self._format_input(test_case.input),
            "context": self._format_context(test_case.context),
        }

        # 简单的模板替换（不使用jinja2，减少依赖）
        prompt = self.prompt_template
        for key, value in context.items():
            prompt = prompt.replace(f"{{{{{key}}}}}", str(value))

        return prompt

    def _format_input(self, input_data) -> str:
        """格式化输入"""
        if isinstance(input_data, dict):
            return json.dumps(input_data, ensure_ascii=False, indent=2)
        return str(input_data) if input_data else ""

    def _format_context(self, context) -> str:
        """格式化上下文"""
        if isinstance(context, list):
            return "\n".join(str(item) for item in context)
        return str(context) if context else ""

    def _call_llm(self, prompt: str) -> str:
        """调用LLM"""
        messages = [
            {"role": "system", "content": "你是一个专业的文案质量评估专家。"},
            {"role": "user", "content": prompt},
        ]

        response = call_office_deepseek(
            messages=messages,
            model=self.model,
            max_token=1024,
        )

        if response is None:
            raise Exception("LLM调用返回空")

        return response

    def _parse_response(self, response: str) -> Dict:
        """解析LLM返回的结果"""
        # 尝试提取JSON
        try:
            # 先找```json ... ```格式
            match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
            if match:
                return json.loads(match.group(1))

            # 再找任意JSON对象
            match = re.search(r"\{.*\}", response, re.DOTALL)
            if match:
                return json.loads(match.group(0))

        except json.JSONDecodeError:
            pass

        # 尝试从文本中提取分数
        score_match = re.search(r"["""'](\d+)\s*分?["""']", response)
        if score_match:
            return {"score": int(score_match.group(1)), "reason": response[:100]}

        # 尝试找数字
        score_match = re.search(r"(\d+)(?:\s*分)?", response)
        if score_match:
            score = int(score_match.group(1))
            if 1 <= score <= 10:
                return {"score": score, "reason": response[:100]}

        # 解析失败
        raise Exception(f"无法解析LLM响应: {response[:200]}")

    def is_successful(self) -> bool:
        return self.score >= self.threshold

    @property
    def __name__(self) -> str:
        return self._name


# 预设的评测指标工厂函数

def create_style_metric(threshold: float = 0.7) -> LLMJudgeMetric:
    """
    创建风格贴合度评测指标

    评估文案是否符合"活泼可爱、元气友好"的人设
    """
    prompt = """## 任务

请评估以下文案的风格贴合度（1-10分）。

## 评估标准

| 分数 | 标准 |
|------|------|
| 9-10 | 非常活泼可爱，表情字符自然，元气感强，极具亲和力 |
| 7-8  | 比较活泼友好，有表情或活泼用语，符合人设 |
| 5-6  | 一般，略有活力但不明显，偏中性 |
| 3-4  | 偏正式或机械，缺乏活力，不太符合人设 |
| 1-2  | 生硬、官方、模板化，完全不符合活泼可爱人设 |

**注意**：
- 严禁使用固定模板化、千篇一律的问候话术
- 严禁使用复访类问候语（如"好久不见"）

## 待评估文案

{{output}}

## 输出格式

```json
{
  "score": <1-10的整数>,
  "reason": "<评分理由，说明优点或问题>"
}
```"""

    return LLMJudgeMetric(
        name="Style Fit",
        criteria="评估是否活泼可爱、元气友好",
        prompt_template=prompt,
        threshold=threshold,
    )


def create_relevance_metric(threshold: float = 0.7) -> LLMJudgeMetric:
    """
    创建主题相关性评测指标

    评估文案是否关联预设问题主题
    """
    prompt = """## 任务

请评估以下文案与预设问题的主题相关性（1-10分）。

## 评估标准

| 分数 | 标准 |
|------|------|
| 9-10 | 完美呼应预设问题主题，自然融入文案 |
| 7-8  | 较好关联预设问题，有过渡或暗示 |
| 5-6  | 有关联但不够紧密，或关联较牵强 |
| 3-4  | 关联很弱，几乎未体现预设问题主题 |
| 1-2  | 完全脱离预设问题主题 |

**注意**：
- 严禁直接复述、机械重复预设问题原文
- 自然的化用和呼应是高分的关键

## 待评估文案

{{output}}

## 预设问题（参考）

{{context}}

## 输出格式

```json
{
  "score": <1-10的整数>,
  "reason": "<评分理由，说明与主题的关联程度>"
}
```"""

    return LLMJudgeMetric(
        name="Theme Relevance",
        criteria="评估是否关联预设问题主题",
        prompt_template=prompt,
        threshold=threshold,
    )


def create_naturalness_metric(threshold: float = 0.7) -> LLMJudgeMetric:
    """
    创建表达自然度评测指标

    评估文案是否流畅自然、不生硬
    """
    prompt = """## 任务

请评估以下文案的表达自然度（1-10分）。

## 评估标准

| 分数 | 标准 |
|------|------|
| 9-10 | 非常自然流畅，像真人说话，完全无机械感 |
| 7-8  | 比较自然，表达顺畅，无明显生硬之处 |
| 5-6  | 基本通顺，但略显平淡或有小瑕疵 |
| 3-4  | 不够自然，有明显生硬或模板痕迹 |
| 1-2  | 非常机械，像机器人固定话术 |

**注意**：
- 避免"您好，我是AI小唯，今天..."这类固定结构
- 多样化、个性化的表达应给予高分

## 待评估文案

{{output}}

## 输出格式

```json
{
  "score": <1-10的整数>,
  "reason": "<评分理由，说明自然流畅程度>"
}
```"""

    return LLMJudgeMetric(
        name="Naturalness",
        criteria="评估是否流畅自然、不生硬",
        prompt_template=prompt,
        threshold=threshold,
    )
