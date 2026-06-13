"""Math reasoning data generator."""

import random
import logging

from generators.base import BaseGenerator
from prompts.math_prompts import (
    MATH_SEED_SYSTEM_PROMPT,
    MATH_SEED_USER_PROMPT_TEMPLATE,
    MATH_TOPICS,
    MATH_AUGMENTATION_PROMPT,
    MATH_DIFFICULTY_UPGRADE_PROMPT,
)
from utils.api_client import AsyncLLMClient

logger = logging.getLogger(__name__)


class MathGenerator(BaseGenerator):
    """Generator for math reasoning training data."""

    def __init__(self, client: AsyncLLMClient):
        super().__init__(client)

    def build_messages(self, difficulty: str, batch_size: int) -> list[dict]:
        topics = random.sample(MATH_TOPICS.get(difficulty, MATH_TOPICS["easy"]), min(3, len(MATH_TOPICS.get(difficulty, []))))
        topics_str = "、".join(topics)

        return [
            {"role": "system", "content": MATH_SEED_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": MATH_SEED_USER_PROMPT_TEMPLATE.format(
                    count=batch_size,
                    difficulty=difficulty,
                    topics=topics_str,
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
                    "answer_value": item.get("answer_value"),
                })
        return valid_items

    def _validate_item(self, item: dict) -> bool:
        required_fields = ["instruction", "output"]
        for field in required_fields:
            if field not in item or not item[field]:
                return False
        output = item.get("output", "")
        has_reasoning = ("<think>" in output or "thinking" in output.lower())
        has_answer = ("<answer>" in output)
        if not has_reasoning or not has_answer:
            return False
        return True

    async def augment(self, item: dict, target_difficulty: str) -> list[dict]:
        """Augment an existing item by rewriting with new numbers/scenario."""
        prompt = MATH_AUGMENTATION_PROMPT.format(
            instruction=item["instruction"],
            output=item["output"],
            target_difficulty=target_difficulty,
        )
        response = await self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9,
            max_tokens=2048,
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
        """Generate a harder version of an existing item."""
        prompt = MATH_DIFFICULTY_UPGRADE_PROMPT.format(
            instruction=item["instruction"],
            output=item["output"],
            source_difficulty=source_difficulty,
            target_difficulty=target_difficulty,
        )
        response = await self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=2048,
        )
        if response is None:
            return []
        parsed = self._try_parse_json(response)
        if parsed and self._validate_item(parsed):
            parsed["_source"] = "difficulty_upgrade"
            parsed["_difficulty"] = target_difficulty
            return [parsed]
        return []
