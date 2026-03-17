"""
guide_copy 任务专用评测指标

提供针对引导语文案的 LLM Judge 评测指标
"""

from evaluate.metrics.llm_judge_metric import LLMJudgeMetric


def create_relevance_metric(
    input_field: str = "input_info", output_field: str = "prompt_1_text", max_samples: int = None, request_interval: float = 0.0
) -> LLMJudgeMetric:
    """
    创建相关性评测指标

    评测生成文案与预设问题的相关性
    """
    prompt_template = """请评测以下AI生成的引导语文案与预设问题的相关性。

## 输入信息
{input_info}

## 生成的文案
{output_text}

## 评测标准
请从以下维度评估文案与预设问题的相关性（分数范围 {min_score}-{max_score}）：

1. **主题相关性（核心）**：文案是否围绕预设问题展开？
   - 5分：文案核心内容就是预设问题的主题
   - 3分：文案提到了预设问题相关的内容，但不是核心
   - 1分：文案与预设问题几乎无关

2. **信息准确性**：文案中提到的商品/优惠信息是否与预设问题一致？
   - 5分：完全一致，没有错误信息
   - 3分：基本正确，但有小问题
   - 1分：有错误或误导信息

请综合以上维度给出总评分，重点关注主题相关性。

## 输出格式
请输出JSON格式：
{{
    "score": 整数分数（{min_score}-{max_score}）,
    "reason": "简要说明评分理由，指出优点或问题"
}}
"""

    return LLMJudgeMetric(
        name="relevance",
        criteria="文案与预设问题的相关性",
        prompt_template=prompt_template,
        input_field=input_field,
        output_field=output_field,
        score_range=(1, 5),
        threshold=3.0,
        max_samples=max_samples,
        request_interval=request_interval,
    )


def create_accuracy_metric(
    input_field: str = "input_info", output_field: str = "prompt_1_text", max_samples: int = None, request_interval: float = 0.0
) -> LLMJudgeMetric:
    """
    创建信息准确性评测指标

    评测文案中天气、时间、用户信息等是否准确
    """
    prompt_template = """请评测以下AI生成的引导语文案中信息的准确性。

## 输入信息
{input_info}

## 生成的文案
{output_text}

## 评测标准
请检查文案中的以下信息是否准确（分数范围 {min_score}-{max_score}）：

1. **时间信息**：
   - 如果文案提到"上午/下午/晚上/夜深"等，是否与当前时间吻合？
   - 如果提到日期，是否正确？

2. **天气信息**：
   - 如果文案提到天气（阵雨、雷阵雨、台风等），是否与输入中的天气一致？
   - 注意：天气只在剧烈变化时才需要提醒（大雨、暴雪、降温、高温、台风等）

3. **用户信息**：
   - 用户昵称是否正确使用？
   - 会员等级（银卡、金卡、超V）是否正确提及？
   - 用户所在城市是否正确？
   - 如果提到用户的生日，是否准确？

4. **商品/优惠信息**：
   - 提到的商品名称是否与预设问题一致？

## 评分标准
- 5分：所有信息都准确无误
- 4分：有个微小瑕疵但不影响整体
- 3分：有小的信息错误
- 2分：有明显的事实错误
- 1分：有严重错误或虚假信息

## 输出格式
请输出JSON格式：
{{
    "score": 整数分数（{min_score}-{max_score}）,
    "reason": "简要说明评分理由，如有错误请具体指出"
}}
"""

    return LLMJudgeMetric(
        name="accuracy",
        criteria="文案中时间、天气、用户信息的准确性",
        prompt_template=prompt_template,
        input_field=input_field,
        output_field=output_field,
        score_range=(1, 5),
        threshold=4.0,  # 信息准确性要求较高
        max_samples=max_samples,
        request_interval=request_interval,
    )


def create_completeness_metric(
    input_field: str = "input_info", output_field: str = "prompt_1_text", max_samples: int = None, request_interval: float = 0.0
) -> LLMJudgeMetric:
    """
    创建完整性评测指标

    评测文案是否包含必要的元素（打招呼、主题、高亮等）
    """
    prompt_template = """请评测以下AI生成的引导语文案的完整性。

## 输入信息
{input_info}

## 生成的文案
{output_text}

## 评测标准
请检查文案是否包含以下必要元素（分数范围 {min_score}-{max_score}）：

1. **打招呼**：是否有亲切的问候语？（如：嗨~、哈喽、上午好呀等）

2. **主题关联**：是否融入了预设问题（有关于某个品类的商品，或者具体的优惠券、活动等等）的主题？

3. **字数控制**：文案长度是否在70-80字之间？
   - 实际字数请以字符数计算（含标点、emoji、空格）

4. **highlights提取**：
   - 如果提供了highlights，请检查是否合理提取了关键词（商品名、优惠等）
   - 不应包含城市、天气、昵称等非重要信息

## 评分标准
- 5分：所有必要元素都具备，且执行得当
- 4分：基本完整，有小的缺失
- 3分：缺少1-2个必要元素
- 2分：明显不完整
- 1分：严重缺失

## 输出格式
请输出JSON格式：
{{
    "score": 整数分数（{min_score}-{max_score}）,
    "reason": "简要说明评分理由，指出缺失的元素或问题"
}}
"""

    return LLMJudgeMetric(
        name="completeness",
        criteria="文案的完整性（打招呼、主题、字数等）",
        prompt_template=prompt_template,
        input_field=input_field,
        output_field=output_field,
        score_range=(1, 5),
        threshold=3.0,
        max_samples=max_samples,
        request_interval=request_interval,
    )
