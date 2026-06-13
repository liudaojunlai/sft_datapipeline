"""Global configuration for SFT data generation pipeline."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class APIConfig:
    base_url: str = "https://xxxxxxx"
    api_key: str = "sk-xxxxxxxxxxxxx"
    model: str = "DeepSeek-V4-Pro"
    max_concurrency: int = 20
    timeout: int = 300
    max_retries: int = 5
    base_retry_delay: float = 1.0


@dataclass
class GenerationConfig:
    target_count: int = 10000
    checkpoint_interval: int = 100
    checkpoint_dir: str = "checkpoints"
    output_dir: str = "output"
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1


@dataclass
class QualityConfig:
    dedup_threshold: float = 0.95
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    difficulty_distribution: dict = field(default_factory=lambda: {
        "easy": 0.33,
        "medium": 0.34,
        "hard": 0.33,
    })
    min_output_length: int = 50
    max_output_length: int = 4000


@dataclass
class PipelineConfig:
    api: APIConfig = field(default_factory=APIConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    scenario: str = "math"  # "math" or "tool_calling"
    augmentation_ratio: float = 0.3  # 30% of data from augmentation
    seed: int = 42
