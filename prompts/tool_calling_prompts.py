"""System prompts for tool calling data generation."""

TOOL_CALLING_SYSTEM_PROMPT = """你是一个专业的AI训练数据工程师，负责生成高质量的function calling对话数据。

## 要求
1. 生成用户意图 + 工具调用 + 工具返回 + 最终回复的完整对话
2. 工具定义必须符合OpenAI function calling格式
3. 对话要自然流畅，用户意图要清晰
4. 覆盖各种常见工具调用场景

## 难度定义
- 简单(easy)：单次工具调用，参数直接从用户消息中提取
- 中等(medium)：需要参数推理或多轮对话确认参数，或包含可选参数
- 困难(hard)：多工具串联调用（2-3个工具），或需要基于第一次调用结果决定后续调用

## 输出格式
严格按照以下JSON格式输出，不要有任何额外文字：
{
    "instruction": "系统提示词，包含可用工具的定义",
    "input": "用户的请求",
    "output": "<think>\\n分析用户意图...\\n确定需要调用的工具...\\n提取/推理参数...\\n</think>\\n<tool_call>\\n{工具调用JSON}\\n</tool_call>\\n<tool_response>\\n{模拟的工具返回}\\n</tool_response>\\n<answer>基于工具返回的最终回复</answer>",
    "difficulty": "easy/medium/hard",
    "tools_used": ["tool_name1", "tool_name2"]
}"""

TOOL_CALLING_USER_PROMPT_TEMPLATE = """请生成{count}条{difficulty}难度的function calling训练数据。

工具类别范围：{categories}

确保工具定义完整、参数类型正确、调用逻辑合理。"""

TOOL_CATEGORIES = {
    "easy": [
        "天气查询", "汇率转换", "翻译服务", "时间查询",
        "计算器", "单位换算", "字典查询", "IP查询"
    ],
    "medium": [
        "邮件发送", "日历管理", "文件操作", "数据库查询",
        "搜索引擎", "订单查询", "用户信息管理", "通知推送"
    ],
    "hard": [
        "航班预订（搜索+选座+支付）", "数据分析流水线",
        "多步骤审批流程", "电商下单（库存查询+优惠计算+下单）",
        "智能客服（意图识别+知识检索+工单创建）",
        "会议安排（查空闲时间+创建会议+发送邀请）"
    ],
}

TOOL_DEFINITIONS_EXAMPLES = """
## 示例工具定义格式
```json
{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "获取指定城市的天气信息",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "温度单位"
                }
            },
            "required": ["city"]
        }
    }
}
```
"""

TOOL_CALLING_AUGMENTATION_PROMPT = """你是一个工具调用数据改编专家。请对以下数据进行改写。

## 改写要求
1. 保持相同的工具调用模式（单次/多次）
2. 更换具体的工具和场景
3. 保持参数结构的复杂度不变
4. 确保工具定义完整正确
5. 难度等级：{target_difficulty}

## 原始数据
instruction: {instruction}
input: {input}
output: {output}

## 输出格式
严格按照以下JSON格式输出：
{{
    "instruction": "新的系统提示词（含工具定义）",
    "input": "新的用户请求",
    "output": "<think>\\n分析...\\n</think>\\n<tool_call>\\n{{调用}}\\n</tool_call>\\n<tool_response>\\n{{返回}}\\n</tool_response>\\n<answer>最终回复</answer>",
    "difficulty": "{target_difficulty}",
    "tools_used": ["tool_names"]
}}"""

TOOL_CALLING_DIFFICULTY_UPGRADE_PROMPT = """你是一个工具调用数据升级专家。请将以下简单的工具调用改编为更复杂的版本。

## 升级策略
- 增加工具调用次数（单次→多次串联）
- 增加参数复杂度（必填→可选+条件参数）
- 引入工具间的数据依赖
- 增加错误处理场景

## 原始数据（{source_difficulty}难度）
instruction: {instruction}
input: {input}
output: {output}

## 目标难度：{target_difficulty}

## 输出格式
严格按照以下JSON格式输出：
{{
    "instruction": "升级后的系统提示词（含工具定义）",
    "input": "升级后的用户请求",
    "output": "<think>\\n分析...\\n</think>\\n<tool_call>\\n{{调用}}\\n</tool_call>\\n<tool_response>\\n{{返回}}\\n</tool_response>\\n<answer>最终回复</answer>",
    "difficulty": "{target_difficulty}",
    "tools_used": ["tool_names"]
}}"""
