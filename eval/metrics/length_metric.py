"""
长度检查指标
"""

from typing import Optional
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class LengthMetric(BaseMetric):
    """
    字数检查指标

    检查文本长度是否在指定范围内（包含边界）

    Example:
        >>> metric = LengthMetric(min_length=50, max_length=75)
        >>> metric.measure(test_case)
        >>> print(metric.score)  # 1.0 或 0.0
    """

    def __init__(self, min_length: int, max_length: int, field: str = "actual_output"):
        """
        Args:
            min_length: 最小字数（包含）
            max_length: 最大字数（包含）
            field: 要检查的字段，默认 "actual_output"
        """
        self.min_length = min_length
        self.max_length = max_length
        self.field = field
        self.threshold = 1.0  # 硬性规则，必须100%通过
        self.score = 0.0
        self.reason = ""

    def measure(self, test_case: LLMTestCase, _=None) -> float:
        """执行测量"""
        # 获取要检查的文本
        text = self._get_text(test_case)
        if text is None:
            self.score = 0.0
            self.reason = f"字段 '{self.field}' 不存在"
            return self.score

        # 计算字数（去除首尾空白）
        char_count = len(text.strip())

        # 判断是否通过
        passed = self.min_length <= char_count <= self.max_length
        self.score = 1.0 if passed else 0.0

        if passed:
            self.reason = f"字数: {char_count} ✓ (要求: {self.min_length}-{self.max_length})"
        else:
            if char_count < self.min_length:
                self.reason = f"字数不足: {char_count} < {self.min_length}"
            else:
                self.reason = f"字数超限: {char_count} > {self.max_length}"

        return self.score

    def _get_text(self, test_case: LLMTestCase) -> Optional[str]:
        """从test_case获取指定字段的文本"""
        if self.field == "actual_output":
            return test_case.actual_output
        elif self.field == "input":
            return str(test_case.input) if test_case.input else None
        elif self.field == "expected_output":
            return test_case.expected_output
        else:
            # 支持从input字典中获取字段
            if isinstance(test_case.input, dict):
                return str(test_case.input.get(self.field, ""))
            return None

    def is_successful(self) -> bool:
        """是否通过评测"""
        return self.score >= self.threshold

    @property
    def __name__(self) -> str:
        return f"Length({self.min_length}-{self.max_length})"
