"""Tool calling data generator."""

import random
import logging

from generators.base import BaseGenerator
from prompts.tool_calling_prompts import (
    TOOL_CALLING_SYSTEM_PROMPT,
    TOOL_CALLING_USER_PROMPT_TEMPLATE,
    TOOL_CATEGORIES,
    TOOL_DEFINITIONS_EXAMPLES,
    TOOL_CALLING_AUGMENTATION_PROMPT,
    TOOL_CALLING_DIFFICULTY_UPGRADE_PROMPT,
)
from utils.api_client import AsyncLLMClient

logger = logging.getLogger(__name__)


class ToolCallingGenerator(BaseGenerator):
    """Generator for tool calling / function calling training data."""

    def __init__(self, client: AsyncLLMClient):
        super().__init__(client)

    def build_messages(self, difficulty: str, batch_size: int) -> list[dict]:
        categories = random.sample(
            TOOL_CATEGORIES.get(difficulty, TOOL_CATEGORIES["easy"]),
            min(3, len(TOOL_CATEGORIES.get(difficulty, []))),
        )
        categories_str = "、".join(categories)

        return [
            {
                "role": "system",
                "content": TOOL_CALLING_SYSTEM_PROMPT + "\n" + TOOL_DEFINITIONS_EXAMPLES,
            },
            {
                "role": "user",
                "content": TOOL_CALLING_USER_PROMPT_TEMPLATE.format(
                    count=batch_size,
                    difficulty=difficulty,
                    categories=categories_str,
                ),
            },
        ]

    def parse_response(self, response: str) -> list[dict]:
        items = self._try_parse_json_list(response)
        valid_items = []
        for item in items:
            if self._validate_item(item):
                valid_items.append({
                    "instruction": item["instruction"],
                    "input": item.get("input", ""),
                    "output": item["output"],
                    "difficulty": item.get("difficulty", "medium"),
                    "tools_used": item.get("tools_used", []),
                })
        return valid_items

    def _validate_item(self, item: dict) -> bool:
        required_fields = ["instruction", "input", "output"]
        for field in required_fields:
            if field not in item or not item[field]:
                return False
        output = item.get("output", "")
        if "<think>" not in output:
            return False
        if "<tool_call>" not in output:
            return False
        if "<answer>" not in output:
            return False
        return True

    async def augment(self, item: dict, target_difficulty: str) -> list[dict]:
        """Augment by rewriting with different tools/scenarios."""
        prompt = TOOL_CALLING_AUGMENTATION_PROMPT.format(
            instruction=item["instruction"],
            input=item["input"],
            output=item["output"],
            target_difficulty=target_difficulty,
        )
        response = await self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9,
            max_tokens=4096,
        )
        if response is None:
            return []
        parsed = self._try_parse_json(response)
        if parsed and self._validate_item(parsed):
            parsed["_source"] = "augmentation"
            parsed["_difficulty"] = target_difficulty
            return [parsed]
        return []

    async def upgrade_difficulty(
        self, item: dict, source_difficulty: str, target_difficulty: str
    ) -> list[dict]:
        """Generate a more complex version with more tool calls."""
        prompt = TOOL_CALLING_DIFFICULTY_UPGRADE_PROMPT.format(
            instruction=item["instruction"],
            input=item["input"],
            output=item["output"],
            source_difficulty=source_difficulty,
            target_difficulty=target_difficulty,
        )
        response = await self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=4096,
        )
        if response is None:
            return []
        parsed = self._try_parse_json(response)
        if parsed and self._validate_item(parsed):
            parsed["_source"] = "difficulty_upgrade"
            parsed["_difficulty"] = target_difficulty
            return [parsed]
        return []
