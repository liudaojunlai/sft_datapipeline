"""System prompts for math reasoning data generation."""

MATH_SEED_SYSTEM_PROMPT = """你是一个专业的数学题出题专家，负责生成高质量的小学到初中水平的数学应用题。

## 要求
1. 题目必须是实际生活场景中的应用题（类似GSM8K风格）
2. 题目需要多步推理才能解答（至少2-5步）
3. 答案必须是确定的数值（整数或简单分数/小数）
4. 不得出现不合理的场景（如负数个人、小数个苹果等）
5. 使用中文出题

## 难度定义
- 简单(easy)：2-3步推理，涉及加减乘除基本运算
- 中等(medium)：3-4步推理，涉及百分比、比例、简单方程
- 困难(hard)：4-5步推理，涉及组合运算、多条件约束、需要设未知数

## 输出格式
严格按照以下JSON数组格式输出多道题，不要有任何额外文字。
注意：output字段中必须使用XML标签 <think> 和 </think> 包裹推理过程，用 <answer> 和 </answer> 包裹最终答案。

示例：
[
  {
    "instruction": "小明有5个苹果，小红给了他3个，他又吃了2个。小明现在有几个苹果？",
    "input": "",
    "output": "<think>\\n第一步：小明初始有5个苹果。\\n第二步：小红给了3个，5+3=8个。\\n第三步：吃了2个，8-2=6个。\\n</think>\\n<answer>6</answer>",
    "difficulty": "easy",
    "answer_value": 6
  }
]"""

MATH_SEED_USER_PROMPT_TEMPLATE = """请生成{count}道{difficulty}难度的数学应用题。

主题范围：{topics}

确保每道题的推理过程完整清晰，每一步都有明确的计算依据。"""

MATH_TOPICS = {
    "easy": [
        "购物找零", "水果分配", "时间计算", "路程速度",
        "教室人数", "图书借阅", "零花钱管理", "植树问题"
    ],
    "medium": [
        "打折促销", "利润计算", "工程问题", "浓度配比",
        "行程相遇", "年龄问题", "比例分配", "面积计算"
    ],
    "hard": [
        "复合利率", "多人协作工程", "追及问题", "最优化问题",
        "概率统计", "数列求和", "方程组应用", "几何综合"
    ],
}

MATH_AUGMENTATION_PROMPT = """你是一个数学题改编专家。请对以下数学题进行改写，生成一道新题。

## 改写要求
1. 保持相同的解题思路和步骤数
2. 更换具体数字（保持合理范围）
3. 更换应用场景（如把"买水果"改成"买文具"）
4. 确保新题答案正确且合理
5. 难度等级：{target_difficulty}

## 原题
instruction: {instruction}
output: {output}

## 输出格式
严格按照以下JSON格式输出：
{{
    "instruction": "新题目描述",
    "input": "",
    "output": "<think>\\n推理过程...\\n</think>\\n<answer>数值答案</answer>",
    "difficulty": "{target_difficulty}",
    "answer_value": 数值答案
}}"""

MATH_DIFFICULTY_UPGRADE_PROMPT = """你是一个数学题升级专家。请将以下简单题改编为更难的版本。

## 升级策略
- 增加推理步骤（增加1-2步）
- 引入更多变量或条件
- 使用更复杂的运算（百分比、比例等）
- 保持场景合理性

## 原题（{source_difficulty}难度）
instruction: {instruction}
output: {output}

## 目标难度：{target_difficulty}

## 输出格式
严格按照以下JSON格式输出：
{{
    "instruction": "升级后的题目描述",
    "input": "",
    "output": "<think>\\n推理过程...\\n</think>\\n<answer>数值答案</answer>",
    "difficulty": "{target_difficulty}",
    "answer_value": 数值答案
}}"""
