"""
格式检查指标

检查文本是否包含禁止的格式（标题、序号、引号等）
"""

import re
from typing import List, Optional
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class FormatMetric(BaseMetric):
    """
    格式检查指标

    检查文本是否包含禁止的格式标记

    Example:
        >>> metric = FormatMetric(forbidden_patterns=[r"^#", r"^\d+\."])
        >>> metric.measure(test_case)
    """

    # 默认禁止的格式
    DEFAULT_PATTERNS = [
        (r"^\s*#+\s*", "标题符号（#）"),
        (r"^\s*\d+[\.、]\s*", "序号（1. 或 1、）"),
        (r'[""''"'']', "引号"),
        (r"[\(\（]\s*注[释释]?\s*[\)\）]", "注释标记"),
        (r"【.*?】", "方括号标记【】"),
        (r"\[.*?\]", "英文方括号[]"),
    ]

    def __init__(
        self,
        forbidden_patterns: Optional[List[str]] = None,
        check_single_line: bool = True,
        field: str = "actual_output"
    ):
        """
        Args:
            forbidden_patterns: 自定义禁止的正则表达式列表
            check_single_line: 是否检查单行（禁止多行文本）
            field: 要检查的字段
        """
        self.patterns = []

        # 使用默认模式或自定义模式
        if forbidden_patterns is None:
            self.patterns = self.DEFAULT_PATTERNS
        else:
            self.patterns = [(p, f"自定义模式{i+1}") for i, p in enumerate(forbidden_patterns)]

        self.check_single_line = check_single_line
        self.field = field
        self.threshold = 1.0
        self.score = 0.0
        self.reason = ""
        self.violations = []

    def measure(self, test_case: LLMTestCase, _=None) -> float:
        """执行测量"""
        text = self._get_text(test_case)
        if text is None:
            self.score = 0.0
            self.reason = f"字段 '{self.field}' 不存在"
            self.violations = []
            return self.score

        self.violations = []

        # 检查禁止的格式
        for pattern, desc in self.patterns:
            if re.search(pattern, text):
                self.violations.append(desc)

        # 检查是否多行
        if self.check_single_line:
            lines = text.strip().split("\n")
            if len(lines) > 1:
                self.violations.append("多行文本（应为一行）")

        # 计算分数
        self.score = 1.0 if len(self.violations) == 0 else 0.0

        if self.score >= self.threshold:
            self.reason = "格式检查通过 ✓"
        else:
            self.reason = f"发现违规格式: {', '.join(self.violations[:3])}"
            if len(self.violations) > 3:
                self.reason += f" 等{len(self.violations)}处"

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
            if isinstance(test_case.input, dict):
                return str(test_case.input.get(self.field, ""))
            return None

    def is_successful(self) -> bool:
        return self.score >= self.threshold

    @property
    def __name__(self) -> str:
        return "FormatCheck"
