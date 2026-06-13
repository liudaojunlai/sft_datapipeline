"""Main pipeline orchestrator for SFT data generation."""

import asyncio
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import PipelineConfig
from generators.math_generator import MathGenerator
from generators.tool_calling_generator import ToolCallingGenerator
from generators.augmentor import DataAugmentor
from quality.checker import QualityChecker, DifficultyBalancer
from utils.api_client import AsyncLLMClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class SFTPipeline:
    """Main orchestrator for the SFT data generation pipeline."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.client = AsyncLLMClient(config.api)
        self.quality_checker = QualityChecker(config.quality)
        self.balancer = DifficultyBalancer(config.quality.difficulty_distribution)

        if config.scenario == "math":
            self.generator = MathGenerator(self.client)
        else:
            self.generator = ToolCallingGenerator(self.client)

        self.augmentor = DataAugmentor(self.client, config.scenario)
        self.accepted_data: list[dict] = []
        self.rejected_data: list[dict] = []
        self._start_time: Optional[float] = None
        self._seen_hashes: set[str] = set()

    def _is_text_duplicate(self, text: str) -> bool:
        """Simple hash-based dedup check."""
        import hashlib
        h = hashlib.md5(text.encode()).hexdigest()
        if h in self._seen_hashes:
            return True
        self._seen_hashes.add(h)
        return False

    async def run(self):
        """Execute the full pipeline."""
        self._start_time = time.time()
        logger.info(f"Starting SFT pipeline: scenario={self.config.scenario}, target={self.config.generation.target_count}")

        # Load checkpoint if exists
        self._load_checkpoint()
        remaining = self.config.generation.target_count - len(self.accepted_data)
        if remaining <= 0:
            logger.info("Target already reached from checkpoint!")
            await self._finalize()
            return

        logger.info(f"Remaining to generate: {remaining} items")

        # Phase 1: Seed generation
        seed_target = int(remaining * (1 - self.config.augmentation_ratio))
        logger.info(f"Phase 1: Generating {seed_target} seed items...")
        await self._generate_seeds(seed_target)

        # Phase 2: Data augmentation
        aug_target = self.config.generation.target_count - len(self.accepted_data)
        if aug_target > 0 and self.accepted_data:
            logger.info(f"Phase 2: Augmenting {aug_target} items...")
            await self._augment_data(aug_target)

        # Phase 3: Final dedup pass (if we overshot)
        if len(self.accepted_data) > self.config.generation.target_count:
            self.accepted_data = self.accepted_data[: self.config.generation.target_count]

        await self._finalize()

    async def _generate_seeds(self, target: int):
        """Generate seed data sequentially (API only supports 1 concurrent request)."""
        generated = 0
        batch_size = 3  # items per API call (smaller = faster response)
        rounds = 0

        while generated < target:
            rounds += 1
            difficulty = self.balancer.get_needed_difficulty()

            # Sequential: one request at a time
            result = await self.generator.generate_batch(difficulty, batch_size)
            await asyncio.sleep(1)  # Rate limit protection

            results = [result]

            for result in results:
                if isinstance(result, Exception):
                    logger.warning(f"Generation batch failed: {result}")
                    continue
                if not isinstance(result, list):
                    continue

                for item in result:
                    passed, reason = self.quality_checker.check_item(
                        item, self.config.scenario
                    )
                    if passed:
                        # Simple text-based dedup (skip embedding API to reduce requests)
                        dedup_text = item["instruction"] + item["output"][:200]
                        if not self._is_text_duplicate(dedup_text):
                            self.accepted_data.append(item)
                            self.balancer.record(
                                item.get("difficulty", item.get("_difficulty", "medium"))
                            )
                            generated += 1
                    else:
                        self.rejected_data.append({"item": item, "reason": reason})

            # Checkpoint every round
            self._save_checkpoint()

            # Progress logging
            elapsed = time.time() - self._start_time
            rate = generated / elapsed if elapsed > 0 else 0
            logger.info(
                f"  Seed progress: {generated}/{target} "
                f"({rate:.1f} items/s, "
                f"pass_rate={self.quality_checker.get_pass_rate():.1%})"
            )

            if rounds > target * 2:
                logger.warning("Too many rounds, breaking to avoid infinite loop")
                break

    async def _augment_data(self, target: int):
        """Augment existing data to reach target count."""
        source_pool = self.accepted_data.copy()
        augmented_items = await self.augmentor.augment_batch(
            source_pool,
            target_count=int(target * 1.5),  # Over-generate to account for quality filtering
            difficulty_distribution=self.config.quality.difficulty_distribution,
        )

        accepted_aug = 0
        for item in augmented_items:
            if accepted_aug >= target:
                break
            passed, reason = self.quality_checker.check_item(item, self.config.scenario)
            if passed:
                dedup_text = item.get("instruction", "") + item.get("output", "")[:200]
                if not self._is_text_duplicate(dedup_text):
                    self.accepted_data.append(item)
                    self.balancer.record(
                        item.get("difficulty", item.get("_difficulty", "medium"))
                    )
                    accepted_aug += 1

        logger.info(f"Augmentation added {accepted_aug} items")
        self._save_checkpoint()

    async def _get_embedding_cached(self, text: str) -> Optional[list[float]]:
        """Get embedding for dedup (with simple caching)."""
        # Truncate for embedding
        text = text[:512]
        return await self.client.get_embedding(text)

    def _save_checkpoint(self):
        """Save current progress to checkpoint file."""
        checkpoint_dir = Path(self.config.generation.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "accepted_count": len(self.accepted_data),
            "rejected_count": len(self.rejected_data),
            "timestamp": datetime.now().isoformat(),
            "config_scenario": self.config.scenario,
            "balancer_counts": self.balancer.counts,
            "quality_stats": self.quality_checker.stats,
            "api_stats": self.client.stats,
        }

        # Save metadata
        meta_path = checkpoint_dir / "checkpoint_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)

        # Save accepted data
        data_path = checkpoint_dir / "checkpoint_data.jsonl"
        with open(data_path, "w", encoding="utf-8") as f:
            for item in self.accepted_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        logger.info(f"Checkpoint saved: {len(self.accepted_data)} accepted items")

    def _load_checkpoint(self):
        """Load from checkpoint if available."""
        checkpoint_dir = Path(self.config.generation.checkpoint_dir)
        data_path = checkpoint_dir / "checkpoint_data.jsonl"
        meta_path = checkpoint_dir / "checkpoint_meta.json"

        if not data_path.exists() or not meta_path.exists():
            return

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if meta.get("config_scenario") != self.config.scenario:
            logger.warning("Checkpoint scenario mismatch, starting fresh")
            return

        self.accepted_data = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.accepted_data.append(json.loads(line))

        # Restore balancer state
        if "balancer_counts" in meta:
            for k, v in meta["balancer_counts"].items():
                self.balancer.counts[k] = v
                self.balancer.total += v

        logger.info(f"Loaded checkpoint: {len(self.accepted_data)} items")

    async def _finalize(self):
        """Finalize pipeline: split data and generate reports."""
        logger.info("Finalizing pipeline...")

        # Remove internal metadata fields
        clean_data = []
        for item in self.accepted_data:
            clean_item = {
                "instruction": item["instruction"],
                "input": item.get("input", ""),
                "output": item["output"],
            }
            clean_data.append(clean_item)

        # Split into train/val/test
        total = len(clean_data)
        train_end = int(total * self.config.generation.train_ratio)
        val_end = train_end + int(total * self.config.generation.val_ratio)

        # Shuffle before splitting
        import random
        random.seed(self.config.seed)
        random.shuffle(clean_data)

        splits = {
            "train": clean_data[:train_end],
            "val": clean_data[train_end:val_end],
            "test": clean_data[val_end:],
        }

        # Save splits
        output_dir = Path(self.config.generation.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for split_name, split_data in splits.items():
            output_path = output_dir / f"{self.config.scenario}_{split_name}.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(split_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved {split_name}: {len(split_data)} items -> {output_path}")

        # Generate quality report
        self._generate_report(output_dir)

        # Close client
        await self.client.close()

        elapsed = time.time() - self._start_time if self._start_time else 0
        logger.info(
            f"Pipeline complete! Total: {total} items in {elapsed:.1f}s"
        )

    def _generate_report(self, output_dir: Path):
        """Generate data quality report."""
        report = {
            "summary": {
                "total_accepted": len(self.accepted_data),
                "total_rejected": len(self.rejected_data),
                "pass_rate": self.quality_checker.get_pass_rate(),
                "scenario": self.config.scenario,
                "generated_at": datetime.now().isoformat(),
            },
            "difficulty_distribution": self.balancer.get_distribution(),
            "difficulty_counts": self.balancer.counts,
            "quality_stats": self.quality_checker.stats,
            "api_stats": self.client.stats,
            "length_stats": self._compute_length_stats(),
            "source_distribution": self._compute_source_distribution(),
        }

        report_path = output_dir / f"{self.config.scenario}_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info(f"Quality report saved to {report_path}")

        # Print human-readable summary
        print("\n" + "=" * 60)
        print("DATA QUALITY REPORT")
        print("=" * 60)
        print(f"Scenario: {self.config.scenario}")
        print(f"Total accepted: {report['summary']['total_accepted']}")
        print(f"Total rejected: {report['summary']['total_rejected']}")
        print(f"Pass rate: {report['summary']['pass_rate']:.1%}")
        print(f"\nDifficulty distribution:")
        for level, ratio in report["difficulty_distribution"].items():
            count = report["difficulty_counts"].get(level, 0)
            print(f"  {level}: {ratio:.1%} ({count} items)")
        print(f"\nOutput length stats:")
        for stat, val in report["length_stats"].items():
            print(f"  {stat}: {val}")
        print(f"\nAPI stats:")
        for stat, val in report["api_stats"].items():
            print(f"  {stat}: {val}")
        print("=" * 60)

    def _compute_length_stats(self) -> dict:
        """Compute output length statistics."""
        lengths = [len(item.get("output", "")) for item in self.accepted_data]
        if not lengths:
            return {"min": 0, "max": 0, "mean": 0, "median": 0}
        return {
            "min": min(lengths),
            "max": max(lengths),
            "mean": int(np.mean(lengths)),
            "median": int(np.median(lengths)),
            "p90": int(np.percentile(lengths, 90)),
        }

    def _compute_source_distribution(self) -> dict:
        """Compute distribution of data sources (seed vs augmentation)."""
        sources = {}
        for item in self.accepted_data:
            source = item.get("_source", "unknown")
            sources[source] = sources.get(source, 0) + 1
        return sources
