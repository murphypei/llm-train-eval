"""
Highlights 连续性评测指标

检查 highlights 是否是对应 text 的连续子串
"""

from typing import Dict, List, Any, Optional
from collections import defaultdict


class HighlightsContinuityMetric:
    """
    Highlights 连续性评测指标

    检查 highlights 是否完整出现在 text 中，且是连续子串

    Example:
        >>> metric = HighlightsContinuityMetric(
        ...     text_field="prompt_1_text",
        ...     highlights_field="prompt_1_highlights"
        ... )
        >>> metric.measure(data_list)
    """

    def __init__(
        self,
        text_field: str,
        highlights_field: str,
    ):
        """
        Args:
            text_field: 文本字段名
            highlights_field: highlights 字段名
        """
        self.text_field = text_field
        self.highlights_field = highlights_field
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
        total_count = len(data_list)
        pass_count = 0
        fail_count = 0

        # 分类统计失败原因
        failure_reasons = defaultdict(int)

        for idx, item in enumerate(data_list):
            text = self._get_field_value(item, self.text_field)
            highlights = self._get_field_value(item, self.highlights_field)

            result = self._check_highlights(idx, text, highlights)
            self.results.append(result)

            if result["passed"]:
                pass_count += 1
            else:
                fail_count += 1
                for reason in result.get("failure_reasons", []):
                    failure_reasons[reason] += 1

        return {
            "metric_name": self.__name__,
            "text_field": self.text_field,
            "highlights_field": self.highlights_field,
            "total_count": total_count,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "pass_rate": round(pass_count / total_count * 100, 2) if total_count > 0 else 0,
            "failure_breakdown": dict(failure_reasons),
            "results": self.results,
        }

    def _check_highlights(self, idx: int, text: Optional[str], highlights: Any) -> Dict:
        """检查 highlights 是否连续"""
        result = {
            "index": idx,
            "text": text[:100] + "..." if text and len(text) > 100 else text,
            "highlights": highlights,
            "passed": True,
            "failure_reasons": [],
            "details": [],
        }

        # 处理空值
        if not text:
            result["passed"] = False
            result["failure_reasons"].append("text_empty")
            return result

        if not highlights:
            result["passed"] = False
            result["failure_reasons"].append("highlights_empty")
            return result

        # 统一 highlights 为列表
        if isinstance(highlights, str):
            # 尝试解析 JSON 字符串
            import json
            try:
                highlights = json.loads(highlights)
            except (json.JSONDecodeError, ValueError):
                # 简单解析：去除方括号，按逗号分割
                highlights = highlights.strip("[]").replace('"', '').replace("'", "").split(",")
                highlights = [h.strip() for h in highlights if h.strip()]

        if not isinstance(highlights, list):
            highlights = [highlights]

        # 检查每个 highlight
        for hl in highlights:
            if not hl:
                continue

            hl_str = str(hl).strip()
            detail = {
                "highlight": hl_str,
                "in_text": False,
                "is_continuous": False,
            }

            # 检查是否在 text 中
            if hl_str not in text:
                detail["in_text"] = False
                result["passed"] = False
                result["failure_reasons"].append("highlight_not_in_text")
            else:
                detail["in_text"] = True
                # 检查是否是连续子串（直接包含即可，不需要额外处理）
                detail["is_continuous"] = True

            result["details"].append(detail)

        return result

    def _get_field_value(self, item: dict, field: str) -> Any:
        """获取字段值，支持嵌套路径"""
        keys = field.split(".")
        value = item
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return None
        return value

    @property
    def __name__(self) -> str:
        return f"HighlightsContinuity({self.text_field}, {self.highlights_field})"
