"""
文本长度分布统计指标

用于统计文本字段的长度分布情况
"""

from collections import defaultdict
from typing import Dict, List, Optional


class LengthDistributionMetric:
    """
    文本长度分布统计指标

    统计指定字段的文本长度分布，支持自定义分段区间

    Example:
        >>> metric = LengthDistributionMetric(
        ...     field="text",
        ...     ranges=[(0, 50), (50, 60), (60, 70), (70, 80), (80, float('inf'))]
        ... )
        >>> metric.measure(data_list)
        >>> print(metric.get_distribution())
    """

    def __init__(
        self,
        field: str,
        ranges: List[tuple],
        range_labels: Optional[List[str]] = None,
    ):
        """
        Args:
            field: 要统计的字段名
            ranges: 长度区间列表，如 [(0, 50), (50, 60), (60, float('inf'))]
            range_labels: 区间标签，如 ["<50", "50-60", "60+"]，不传则自动生成
        """
        self.field = field
        self.ranges = ranges
        self.range_labels = range_labels or self._generate_labels(ranges)
        self.distribution: Dict[str, int] = defaultdict(int)
        self.total_count = 0
        self.details: List[dict] = []

    def _generate_labels(self, ranges: List[tuple]) -> List[str]:
        """自动生成区间标签"""
        labels = []
        for i, (start, end) in enumerate(ranges):
            if end == float("inf"):
                labels.append(f">{start}")
            elif i == 0 and start == 0:
                labels.append(f"<{end}")
            else:
                labels.append(f"{start}-{end}")
        return labels

    def measure(self, data_list: List[dict]) -> Dict[str, any]:
        """
        执行统计

        Args:
            data_list: 数据列表，每个元素是字典

        Returns:
            统计结果字典
        """
        self.distribution = defaultdict(int)
        self.details = []
        self.total_count = len(data_list)

        for idx, item in enumerate(data_list):
            text = self._get_field_value(item, self.field)
            if text is None:
                length = 0
            else:
                length = len(str(text).strip())

            # 确定所属区间
            range_idx = self._get_range_index(length)
            label = self.range_labels[range_idx] if range_idx >= 0 else "other"
            self.distribution[label] += 1

            self.details.append(
                {
                    "index": idx,
                    "field": self.field,
                    "length": length,
                    "range": label,
                }
            )

        return self.get_result()

    def _get_field_value(self, item: dict, field: str) -> Optional[str]:
        """获取字段值，支持嵌套路径（点号分隔）"""
        keys = field.split(".")
        value = item
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return None
        return value

    def _get_range_index(self, length: int) -> int:
        """获取长度对应的区间索引"""
        for idx, (start, end) in enumerate(self.ranges):
            if start <= length < end or (end == float("inf") and length >= start):
                return idx
        return -1

    def get_result(self) -> Dict[str, any]:
        """获取统计结果"""
        if self.total_count == 0:
            return {
                "metric_name": self.__name__,
                "field": self.field,
                "total_count": 0,
                "distribution": {},
                "distribution_pct": {},
            }

        distribution_pct = {
            label: round(count / self.total_count * 100, 2) for label, count in self.distribution.items()
        }

        return {
            "metric_name": self.__name__,
            "field": self.field,
            "total_count": self.total_count,
            "distribution": dict(self.distribution),
            "distribution_pct": distribution_pct,
        }

    def get_distribution(self) -> Dict[str, int]:
        """获取分布统计"""
        return dict(self.distribution)

    @property
    def __name__(self) -> str:
        return f"LengthDistribution({self.field})"
