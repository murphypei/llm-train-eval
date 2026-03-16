"""
数据适配器基类

定义数据适配的标准接口
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class BaseAdapter(ABC):
    """
    数据适配器基类

    每个评测任务需要实现自己的适配器，将原始数据转换为标准格式

    标准格式示例：
    {
        "id": "唯一标识",
        "fields": {
            "field_name": field_value,
            ...
        },
        "metadata": {
            "source_file": "原始文件路径",
            "row_index": 0,
            ...
        }
    }
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Args:
            config: 适配器配置
        """
        self.config = config or {}

    @abstractmethod
    def load_data(self, data_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """
        加载原始数据

        Args:
            data_path: 数据文件路径

        Returns:
            标准格式的数据列表
        """
        pass

    @abstractmethod
    def extract_field(self, item: Dict[str, Any], field_name: str) -> Any:
        """
        从数据项中提取指定字段

        Args:
            item: 数据项
            field_name: 字段名

        Returns:
            字段值
        """
        pass

    def get_available_fields(self) -> List[str]:
        """
        获取该适配器支持的所有字段名

        Returns:
            字段名列表
        """
        return []
