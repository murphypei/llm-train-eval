"""
列表元素数量分布统计指标

用于统计列表字段的元素个数分布
"""

import json
from collections import defaultdict
from typing import Dict, List, Optional, Union


class ListLengthDistributionMetric:
    """
    列表元素数量分布统计指标

    统计指定字段的列表元素个数分布，支持自定义分段区间

    Example:
        >>> metric = ListLengthDistributionMetric(
        ...     field="highlights",
        ...     ranges=[(0, 1), (1, 2), (2, 3), (3, float('inf'))],
        ...     range_labels=["0", "1", "2", ">3"]
        ... )
        >>> metric.measure(data_list)
        >>> print(metric.get_distribution())
    """

    def __init__(
        self,
        field: str,
        ranges: List[tuple],
        range_labels: Optional[List[str]] = None,
        parse_json: bool = True,
    ):
        """
        Args:
            field: 要统计的字段名
            ranges: 元素数量区间列表，如 [(0, 1), (1, 2), (2, float('inf'))]
            range_labels: 区间标签，不传则自动生成
            parse_json: 是否尝试将字符串解析为JSON列表
        """
        self.field = field
        self.ranges = ranges
        self.range_labels = range_labels or self._generate_labels(ranges)
        self.parse_json = parse_json
        self.distribution: Dict[str, int] = defaultdict(int)
        self.total_count = 0
        self.details: List[dict] = []

    def _generate_labels(self, ranges: List[tuple]) -> List[str]:
        """自动生成区间标签"""
        labels = []
        for i, (start, end) in enumerate(ranges):
            if end == float("inf"):
                labels.append(f">{int(start)}")
            elif start == end - 1:
                # 单个数字区间，如 (0, 1) 表示 0 个
                labels.append(str(int(start)))
            elif i == 0 and start == 0:
                labels.append(f"<{int(end)}")
            else:
                labels.append(f"{int(start)}-{int(end)}")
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
            raw_value = self._get_field_value(item, self.field)
            list_length = self._get_list_length(raw_value)

            # 确定所属区间
            range_idx = self._get_range_index(list_length)
            label = self.range_labels[range_idx] if range_idx >= 0 else "other"
            self.distribution[label] += 1

            self.details.append(
                {
                    "index": idx,
                    "field": self.field,
                    "list_length": list_length,
                    "range": label,
                }
            )

        return self.get_result()

    def _get_field_value(self, item: dict, field: str) -> any:
        """获取字段值，支持嵌套路径（点号分隔）"""
        keys = field.split(".")
        value = item
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return None
        return value

    def _get_list_length(self, value: any) -> int:
        """获取列表长度，处理多种格式"""
        if value is None:
            return 0

        # 已经是列表
        if isinstance(value, list):
            return len(value)

        # 字符串，尝试解析
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return 0

            # 尝试JSON解析
            if self.parse_json:
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, list):
                        return len(parsed)
                except (json.JSONDecodeError, ValueError):
                    pass

            # 尝试按逗号分割（简单解析）
            if value.startswith("[") and value.endswith("]"):
                # 去除方括号后按逗号分割
                inner = value[1:-1].strip()
                if not inner:
                    return 0
                # 简单计数逗号分隔的元素
                return len([x for x in inner.split(",") if x.strip()])

            # 普通字符串，计为1个
            return 1

        # 其他类型
        return 1 if value else 0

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
        return f"ListLengthDistribution({self.field})"
