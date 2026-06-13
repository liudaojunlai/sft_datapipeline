"""Entry point for the SFT data generation pipeline."""

import argparse
import asyncio
import os
import sys

from config import PipelineConfig, APIConfig, GenerationConfig, QualityConfig
from pipeline import SFTPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Automated SFT Training Data Generation Pipeline"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=["math", "tool_calling"],
        default="math",
        help="Generation scenario (default: math)",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=10000,
        help="Target number of data items (default: 10000)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="Max concurrent API calls (default: 20)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model to use for generation (default: from config.py)",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="API base URL (default: from env OPENAI_API_BASE or https://api.openai.com/v1)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (default: from env OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory (default: output)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Checkpoint directory (default: checkpoints)",
    )
    parser.add_argument(
        "--augmentation-ratio",
        type=float,
        default=0.3,
        help="Ratio of data from augmentation (default: 0.3)",
    )
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.95,
        help="FAISS dedup similarity threshold (default: 0.95)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


def build_config(args) -> PipelineConfig:
    default_config = APIConfig()
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "") or default_config.api_key
    api_base = args.api_base or os.environ.get(
        "OPENAI_API_BASE", ""
    ) or default_config.base_url

    if not api_key:
        print("ERROR: API key required. Set OPENAI_API_KEY env var or use --api-key or set in config.py")
        sys.exit(1)

    return PipelineConfig(
        api=APIConfig(
            base_url=api_base,
            api_key=api_key,
            model=args.model or default_config.model,
            max_concurrency=args.concurrency,
        ),
        generation=GenerationConfig(
            target_count=args.target,
            output_dir=args.output_dir,
            checkpoint_dir=args.checkpoint_dir,
        ),
        quality=QualityConfig(
            dedup_threshold=args.dedup_threshold,
        ),
        scenario=args.scenario,
        augmentation_ratio=args.augmentation_ratio,
        seed=args.seed,
    )


async def main():
    args = parse_args()
    config = build_config(args)

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║         SFT Data Generation Pipeline                        ║
╠══════════════════════════════════════════════════════════════╣
║  Scenario:     {config.scenario:<44}║
║  Target:       {config.generation.target_count:<44}║
║  Model:        {config.api.model:<44}║
║  Concurrency:  {config.api.max_concurrency:<44}║
║  Augmentation: {config.augmentation_ratio:.0%}{'':<42}║
║  Output:       {config.generation.output_dir:<44}║
╚══════════════════════════════════════════════════════════════╝
""")

    pipeline = SFTPipeline(config)
    await pipeline.run()


if __name__ == "__main__":
    asyncio.run(main())
