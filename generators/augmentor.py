"""Data augmentation module for expanding training data."""

import asyncio
import random
import logging
from typing import Optional

from generators.math_generator import MathGenerator
from generators.tool_calling_generator import ToolCallingGenerator
from utils.api_client import AsyncLLMClient

logger = logging.getLogger(__name__)


class DataAugmentor:
    """Augments existing data through rewriting and difficulty upgrades."""

    def __init__(self, client: AsyncLLMClient, scenario: str = "math"):
        self.client = client
        self.scenario = scenario
        if scenario == "math":
            self.generator = MathGenerator(client)
        else:
            self.generator = ToolCallingGenerator(client)

    async def augment_batch(
        self,
        source_items: list[dict],
        target_count: int,
        difficulty_distribution: dict[str, float],
    ) -> list[dict]:
        """Generate augmented data from source items.

        Strategies:
        1. Rewrite: Change numbers/scenario, keep same difficulty
        2. Upgrade: Make easy items harder
        """
        augmented = []
        tasks = []

        for _ in range(target_count):
            source = random.choice(source_items)
            strategy = self._pick_strategy(source, difficulty_distribution)

            if strategy == "rewrite":
                target_diff = source.get("difficulty", source.get("_difficulty", "medium"))
                tasks.append(self.generator.augment(source, target_diff))
            elif strategy == "upgrade":
                source_diff = source.get("difficulty", source.get("_difficulty", "easy"))
                target_diff = self._get_upgrade_target(source_diff)
                tasks.append(
                    self.generator.upgrade_difficulty(source, source_diff, target_diff)
                )

        # Execute sequentially (API doesn't support concurrency)
        for i, task in enumerate(tasks):
            try:
                result = await task
                if isinstance(result, list) and result:
                    augmented.extend(result)
            except Exception as e:
                logger.warning(f"Augmentation task {i} failed: {e}")
            if (i + 1) % 10 == 0:
                logger.info(f"  Augmentation progress: {i+1}/{len(tasks)}, produced {len(augmented)} items")
            await asyncio.sleep(1)

        logger.info(f"Augmentation produced {len(augmented)} items from {target_count} attempts")
        return augmented

    def _pick_strategy(self, item: dict, difficulty_distribution: dict) -> str:
        """Pick augmentation strategy based on current needs."""
        difficulty = item.get("difficulty", item.get("_difficulty", "medium"))
        if difficulty == "easy" and random.random() < 0.4:
            return "upgrade"
        if difficulty == "medium" and random.random() < 0.2:
            return "upgrade"
        return "rewrite"

    def _get_upgrade_target(self, source_difficulty: str) -> str:
        """Determine target difficulty for upgrade."""
        upgrade_map = {
            "easy": "medium",
            "medium": "hard",
            "hard": "hard",
        }
        return upgrade_map.get(source_difficulty, "medium")
