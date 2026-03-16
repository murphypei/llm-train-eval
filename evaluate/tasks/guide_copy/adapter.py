"""
guide_copy 任务数据适配器

将 guide_copy 的 CSV 数据转换为标准格式

原始数据结构：
- input_info: 输入信息（多行文本）
- prompt_1_text, prompt_1_highlights: 第一组生成结果
- prompt_2_text, prompt_2_highlights: 第二组生成结果
- prompt_3_text, prompt_3_highlights: 第三组生成结果

适配后标准格式：
{
    "id": "row_index",
    "fields": {
        "input_info": "...",
        "prompt_1_text": "...",
        "prompt_1_highlights": [...],
        "prompt_2_text": "...",
        "prompt_2_highlights": [...],
        "prompt_3_text": "...",
        "prompt_3_highlights": [...],
    },
    "metadata": {
        "source_file": "...",
        "row_index": 0,
        "prompt_count": 3,
    }
}
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Union

import pandas as pd

from evaluate.adapter.base import BaseAdapter


class GuideCopyAdapter(BaseAdapter):
    """
    guide_copy 任务数据适配器
    """

    # 该任务支持的字段
    FIELDS = [
        "input_info",
        "prompt_1_text",
        "prompt_1_highlights",
        "prompt_2_text",
        "prompt_2_highlights",
        "prompt_3_text",
        "prompt_3_highlights",
    ]

    def load_data(self, data_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """
        加载 guide_copy CSV 数据

        Args:
            data_path: CSV 文件路径

        Returns:
            标准格式的数据列表
        """
        data_path = Path(data_path)

        if not data_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {data_path}")

        # 读取 CSV
        df = pd.read_csv(data_path, encoding="utf-8")

        results = []
        for idx, row in df.iterrows():
            item = {
                "id": f"row_{idx}",
                "fields": {},
                "metadata": {
                    "source_file": str(data_path),
                    "row_index": idx,
                    "prompt_count": 3,
                },
            }

            # 提取所有字段
            for field in self.FIELDS:
                if field in df.columns:
                    raw_value = row.get(field)
                    item["fields"][field] = self._parse_field(field, raw_value)

            results.append(item)

        return results

    def _parse_field(self, field_name: str, raw_value: Any) -> Any:
        """
        解析字段值

        highlights 字段是 JSON 字符串，需要解析为列表
        """
        if pd.isna(raw_value):
            return "" if "text" in field_name else []

        # highlights 字段解析为列表
        if "highlights" in field_name:
            return self._parse_highlights(raw_value)

        # text 字段保持字符串
        return str(raw_value)

    def _parse_highlights(self, value: Any) -> List[str]:
        """解析 highlights 字段（JSON 字符串 -> 列表）"""
        if pd.isna(value):
            return []

        value_str = str(value).strip()
        if not value_str:
            return []

        # 已经是列表
        if isinstance(value, list):
            return value

        # 尝试 JSON 解析
        try:
            parsed = json.loads(value_str)
            if isinstance(parsed, list):
                return parsed
            return [str(parsed)]
        except (json.JSONDecodeError, ValueError):
            pass

        # 简单解析：去除方括号，按逗号分割
        if value_str.startswith("[") and value_str.endswith("]"):
            inner = value_str[1:-1].strip()
            if not inner:
                return []
            # 去除引号，分割元素
            items = []
            for item in inner.split(","):
                item = item.strip().strip('"').strip("'")
                if item:
                    items.append(item)
            return items

        # 普通字符串，作为单元素列表
        return [value_str]

    def extract_field(self, item: Dict[str, Any], field_name: str) -> Any:
        """
        从数据项中提取指定字段

        Args:
            item: 数据项（标准格式）
            field_name: 字段名

        Returns:
            字段值
        """
        # 优先从 fields 中获取
        if "fields" in item and field_name in item["fields"]:
            return item["fields"][field_name]

        # 直接从 item 获取（兼容）
        return item.get(field_name)

    def get_available_fields(self) -> List[str]:
        """获取该适配器支持的所有字段名"""
        return self.FIELDS.copy()

    def get_prompt_fields(self, prompt_index: int) -> Dict[str, str]:
        """
        获取指定 prompt 的字段名

        Args:
            prompt_index: prompt 序号（1, 2, 3）

        Returns:
            {"text": "prompt_X_text", "highlights": "prompt_X_highlights"}
        """
        return {
            "text": f"prompt_{prompt_index}_text",
            "highlights": f"prompt_{prompt_index}_highlights",
        }


# 适配器实例（供外部导入使用）
def create_adapter(config: Dict = None) -> GuideCopyAdapter:
    """创建适配器实例"""
    return GuideCopyAdapter(config)
