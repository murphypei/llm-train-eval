"""
幻觉检测指标

检查生成的文本是否包含未传入的信息
"""

import re
from typing import Dict, List, Optional
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class HallucinationMetric(BaseMetric):
    """
    幻觉检测指标

    检测文本中是否编造了未明确传入的信息
    （天气、生日祝福、星座、用户喜好等）

    Example:
        >>> metric = HallucinationMetric()
        >>> metric.measure(test_case)
    """

    def __init__(self, field: str = "actual_output", context_field: str = "context"):
        """
        Args:
            field: 要检查的生成文本字段
            context_field: 包含参考信息的字段（如input或context）
        """
        self.field = field
        self.context_field = context_field
        self.threshold = 1.0
        self.score = 0.0
        self.reason = ""
        self.violations = []

    def measure(self, test_case: LLMTestCase, _=None) -> float:
        """执行测量"""
        text = self._get_text(test_case)
        context = self._get_context(test_case)

        if text is None:
            self.score = 0.0
            self.reason = "无文本内容"
            return self.score

        self.violations = []

        # 从context提取信息
        context_data = self._parse_context(context)

        # 1. 检查天气幻觉
        self._check_weather_hallucination(text, context_data)

        # 2. 检查生日祝福幻觉
        self._check_birthday_hallucination(text, context_data)

        # 3. 检查星座幻觉
        self._check_constellation_hallucination(text, context_data)

        # 4. 检查喜好幻觉
        self._check_preference_hallucination(text, context_data)

        # 计算分数
        self.score = 1.0 if len(self.violations) == 0 else 0.0

        if self.score >= self.threshold:
            self.reason = "无幻觉 ✓"
        else:
            types = list(set(v["type"] for v in self.violations))
            self.reason = f"发现{len(self.violations)}处幻觉: {', '.join(types[:2])}"

        return self.score

    def _check_weather_hallucination(self, text: str, context_data: Dict):
        """检查天气相关幻觉"""
        weather = context_data.get("weather", "")

        # 天气为空或未传入，不应提及
        if not weather or not weather.strip():
            weather_keywords = ["降温", "升温", "下雨", "雨", "高温", "低温", "天气", "冷", "热", "雪", "风"]
            for keyword in weather_keywords:
                if keyword in text:
                    # 排除商品相关（如"保暖"是商品属性）
                    if keyword in ["冷", "热"] and self._is_product_related(text):
                        continue
                    self.violations.append({
                        "type": "天气幻觉",
                        "keyword": keyword,
                        "reason": "天气信息未传入，不应提及",
                    })
                    break  # 只记录一次

    def _check_birthday_hallucination(self, text: str, context_data: Dict):
        """检查生日祝福幻觉"""
        birthday = context_data.get("birthday", "")
        today = context_data.get("today_date", "")

        if birthday and today:
            # 判断今天是否生日
            if not self._is_birthday_today(birthday, today):
                birthday_keywords = ["生日快乐", "生辰", "生日优惠", "生日祝福"]
                for keyword in birthday_keywords:
                    if keyword in text:
                        self.violations.append({
                            "type": "生日幻觉",
                            "keyword": keyword,
                            "reason": "今天不是用户生日，不应祝福",
                        })
                        break

    def _check_constellation_hallucination(self, text: str, context_data: Dict):
        """检查星座幻觉"""
        constellation = context_data.get("constellation", "")

        if not constellation:
            constellations = ["白羊座", "金牛座", "双子座", "巨蟹座", "狮子座", "处女座",
                            "天秤座", "天蝎座", "射手座", "摩羯座", "水瓶座", "双鱼座"]
            for c in constellations:
                if c in text:
                    self.violations.append({
                        "type": "星座幻觉",
                        "keyword": c,
                        "reason": "星座信息未传入，不应提及",
                    })
                    break

    def _check_preference_hallucination(self, text: str, context_data: Dict):
        """检查喜好幻觉"""
        preference_keywords = ["您喜欢", "你爱", "您的爱好", "您的偏好", "您偏爱", "您最爱"]
        for keyword in preference_keywords:
            if keyword in text:
                self.violations.append({
                    "type": "喜好幻觉",
                    "keyword": keyword,
                    "reason": "用户喜好信息未传入，不应假设",
                })
                break

    def _is_product_related(self, text: str) -> bool:
        """判断是否是商品属性描述"""
        product_keywords = ["羊毛衫", "外套", "衣服", "服装", "保暖", "防风", "防水", "加绒"]
        for pk in product_keywords:
            if pk in text:
                return True
        return False

    def _is_birthday_today(self, birthday: str, today: str) -> bool:
        """判断今天是否是生日（比较月日）"""
        try:
            # 格式: 1990-02-24 或 1990/02/24
            birthday = birthday.replace("/", "-")
            today = today.replace("/", "-")
            birth_month_day = birthday[5:10]  # "02-24"
            today_month_day = today[5:10]      # "02-28"
            return birth_month_day == today_month_day
        except:
            return False

    def _parse_context(self, context) -> Dict:
        """解析上下文，提取关键信息"""
        data = {
            "weather": "",
            "birthday": "",
            "today_date": "",
            "constellation": "",
        }

        if isinstance(context, dict):
            # 直接从字典提取
            data["weather"] = context.get("weather", "")
            data["today_date"] = context.get("today_date", "")

            user_info = context.get("user_info", {})
            if isinstance(user_info, dict):
                data["birthday"] = user_info.get("生日", "")
                data["constellation"] = user_info.get("星座", "")

        elif isinstance(context, list) and len(context) > 0:
            # 尝试从列表的第一个元素提取
            first = context[0]
            if isinstance(first, dict):
                return self._parse_context(first)

        return data

    def _get_text(self, test_case: LLMTestCase) -> Optional[str]:
        """获取要检查的文本"""
        if self.field == "actual_output":
            return test_case.actual_output
        return str(test_case.input) if test_case.input else None

    def _get_context(self, test_case: LLMTestCase):
        """获取上下文信息"""
        if self.context_field == "context":
            return test_case.context
        elif self.context_field == "input":
            return test_case.input
        return None

    def is_successful(self) -> bool:
        return self.score >= self.threshold

    @property
    def __name__(self) -> str:
        return "Hallucination"
