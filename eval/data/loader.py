"""
统一数据加载器

支持 JSON、Excel、Parquet、CSV 等多种格式
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

from deepeval.test_case import LLMTestCase


class DataLoader:
    """
    统一数据加载器

    支持字段映射，将各种数据格式转换为 DeepEval 的 LLMTestCase

    Example:
        >>> # JSON 加载
        >>> cases = DataLoader.from_json(
        ...     "data.json",
        ...     mapping={"input": "user_info", "actual_output": "generated_text"}
        ... )

        >>> # Excel 加载
        >>> cases = DataLoader.from_excel(
        ...     "data.xlsx",
        ...     mapping={"input": "question", "actual_output": "answer"}
        ... )
    """

    @staticmethod
    def from_json(
        path: Union[str, Path],
        mapping: Optional[Dict[str, str]] = None
    ) -> List[LLMTestCase]:
        """
        从 JSON 文件加载

        Args:
            path: JSON 文件路径
            mapping: 字段映射，将文件字段映射到标准字段
                    标准字段: "input", "actual_output", "expected_output", "context"
                    示例: {"input": "user_info", "actual_output": "generated_text"}

        Returns:
            LLMTestCase 列表
        """
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 如果不是列表，包装成列表
        if not isinstance(data, list):
            data = [data]

        return [DataLoader._convert_to_test_case(item, mapping) for item in data]

    @staticmethod
    def from_excel(
        path: Union[str, Path],
        mapping: Optional[Dict[str, str]] = None,
        sheet_name: Union[str, int] = 0
    ) -> List[LLMTestCase]:
        """
        从 Excel 文件加载

        Args:
            path: Excel 文件路径
            mapping: 字段映射
            sheet_name: 工作表名称或索引

        Returns:
            LLMTestCase 列表
        """
        if not PANDAS_AVAILABLE:
            raise ImportError("读取 Excel 需要安装 pandas: pip install pandas openpyxl")

        df = pd.read_excel(path, sheet_name=sheet_name)
        return DataLoader._from_dataframe(df, mapping)

    @staticmethod
    def from_parquet(
        path: Union[str, Path],
        mapping: Optional[Dict[str, str]] = None
    ) -> List[LLMTestCase]:
        """
        从 Parquet 文件加载

        Args:
            path: Parquet 文件路径
            mapping: 字段映射

        Returns:
            LLMTestCase 列表
        """
        if not PANDAS_AVAILABLE:
            raise ImportError("读取 Parquet 需要安装 pandas: pip install pandas pyarrow")

        df = pd.read_parquet(path)
        return DataLoader._from_dataframe(df, mapping)

    @staticmethod
    def from_csv(
        path: Union[str, Path],
        mapping: Optional[Dict[str, str]] = None,
        encoding: str = "utf-8"
    ) -> List[LLMTestCase]:
        """
        从 CSV 文件加载

        Args:
            path: CSV 文件路径
            mapping: 字段映射
            encoding: 文件编码

        Returns:
            LLMTestCase 列表
        """
        if not PANDAS_AVAILABLE:
            raise ImportError("读取 CSV 需要安装 pandas: pip install pandas")

        df = pd.read_csv(path, encoding=encoding)
        return DataLoader._from_dataframe(df, mapping)

    @staticmethod
    def from_dicts(
        data: List[Dict],
        mapping: Optional[Dict[str, str]] = None
    ) -> List[LLMTestCase]:
        """
        从字典列表加载

        Args:
            data: 字典列表
            mapping: 字段映射

        Returns:
            LLMTestCase 列表
        """
        return [DataLoader._convert_to_test_case(item, mapping) for item in data]

    @staticmethod
    def _from_dataframe(df, mapping: Optional[Dict[str, str]] = None) -> List[LLMTestCase]:
        """从 DataFrame 转换为 TestCase"""
        return [
            DataLoader._convert_to_test_case(row.to_dict(), mapping)
            for _, row in df.iterrows()
        ]

    @staticmethod
    def _convert_to_test_case(item: Dict, mapping: Optional[Dict[str, str]]) -> LLMTestCase:
        """
        将字典转换为 LLMTestCase

        支持字段映射和嵌套字段访问（点号路径）
        """
        if mapping is None:
            # 默认映射
            mapping = {
                "input": "input",
                "actual_output": "output",
                "expected_output": "reference",
                "context": "context",
            }

        return LLMTestCase(
            input=DataLoader._get_field(item, mapping.get("input", "input")),
            actual_output=DataLoader._get_field(item, mapping.get("actual_output", "output")),
            expected_output=DataLoader._get_field(item, mapping.get("expected_output", "reference")),
            context=DataLoader._get_field(item, mapping.get("context", "context")),
            retrieval_context=DataLoader._get_field(item, mapping.get("retrieval_context", "retrieval_context")),
        )

    @staticmethod
    def _get_field(data: Dict, path: str) -> Any:
        """
        获取嵌套字段值

        支持点号路径，如：
        - "user_info.nickname" 访问 data["user_info"]["nickname"]
        - "questions.0" 访问 data["questions"][0]
        """
        if not path:
            return None

        keys = path.split(".")
        value = data

        for key in keys:
            if value is None:
                return None

            if isinstance(value, dict):
                value = value.get(key)
            elif isinstance(value, list):
                try:
                    index = int(key)
                    value = value[index] if 0 <= index < len(value) else None
                except (ValueError, IndexError):
                    return None
            else:
                return None

        return value

    @staticmethod
    def auto_load(
        path: Union[str, Path],
        mapping: Optional[Dict[str, str]] = None,
        **kwargs
    ) -> List[LLMTestCase]:
        """
        自动根据文件扩展名选择加载方式

        Args:
            path: 文件路径
            mapping: 字段映射
            **kwargs: 额外的加载参数

        Returns:
            LLMTestCase 列表
        """
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix == ".json":
            return DataLoader.from_json(path, mapping)
        elif suffix in [".xlsx", ".xls"]:
            return DataLoader.from_excel(path, mapping, **kwargs)
        elif suffix == ".parquet":
            return DataLoader.from_parquet(path, mapping)
        elif suffix == ".csv":
            return DataLoader.from_csv(path, mapping, **kwargs)
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")
