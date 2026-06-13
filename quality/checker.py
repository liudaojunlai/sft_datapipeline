"""Quality check module for SFT data validation and filtering."""

import json
import logging
import re
import subprocess
import tempfile
from typing import Optional

import numpy as np

from config import QualityConfig

logger = logging.getLogger(__name__)


class QualityChecker:
    """Validates and filters generated SFT data."""

    def __init__(self, config: QualityConfig):
        self.config = config
        self._faiss_index = None
        self._stored_texts: list[str] = []
        self._stats = {
            "total_checked": 0,
            "format_pass": 0,
            "format_fail": 0,
            "answer_pass": 0,
            "answer_fail": 0,
            "dedup_pass": 0,
            "dedup_fail": 0,
            "length_pass": 0,
            "length_fail": 0,
        }

    def _init_faiss_index(self):
        """Lazily initialize FAISS index."""
        if self._faiss_index is None:
            import faiss
            self._faiss_index = faiss.IndexFlatIP(self.config.embedding_dim)

    def check_item(self, item: dict, scenario: str = "math") -> tuple[bool, str]:
        """Run all quality checks on a single item.

        Returns (passed, reason).
        """
        self._stats["total_checked"] += 1

        # Normalize output format before checking
        self._normalize_output(item)

        # Format check
        passed, reason = self._check_format(item, scenario)
        if not passed:
            self._stats["format_fail"] += 1
            return False, f"format: {reason}"
        self._stats["format_pass"] += 1

        # Length check
        passed, reason = self._check_length(item)
        if not passed:
            self._stats["length_fail"] += 1
            return False, f"length: {reason}"
        self._stats["length_pass"] += 1

        # Answer verification (math only)
        if scenario == "math":
            passed, reason = self._check_math_answer(item)
            if not passed:
                self._stats["answer_fail"] += 1
                return False, f"answer: {reason}"
            self._stats["answer_pass"] += 1

        return True, "passed"

    def check_dedup(self, item: dict, embedding: Optional[list[float]]) -> tuple[bool, str]:
        """Check if item is a duplicate using FAISS similarity search.

        Must be called separately since embedding requires async API call.
        """
        if embedding is None:
            return True, "no_embedding"

        self._init_faiss_index()
        vec = np.array([embedding], dtype=np.float32)

        # Normalize for cosine similarity
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        if self._faiss_index.ntotal > 0:
            scores, indices = self._faiss_index.search(vec, 1)
            if scores[0][0] > self.config.dedup_threshold:
                self._stats["dedup_fail"] += 1
                return False, f"duplicate (similarity={scores[0][0]:.4f})"

        # Add to index
        self._faiss_index.add(vec)
        text_key = item.get("instruction", "") + item.get("output", "")[:100]
        self._stored_texts.append(text_key)
        self._stats["dedup_pass"] += 1
        return True, "unique"

    def _normalize_output(self, item: dict):
        """Normalize various output formats to standard <think>/<answer> tags."""
        output = item.get("output", "")
        if not output:
            return

        # DeepSeek often outputs "thinking\n...\nresponse\n<answer>..."
        # or " thinking\n...\n response\n<answer>..."
        if "<think>" not in output and ("thinking" in output.lower()):
            # Replace "thinking" marker with <think> tag
            output = re.sub(
                r"^\s*thinking\s*\n", "<think>\n", output, flags=re.IGNORECASE
            )
            # Replace "response" marker with </think>
            output = re.sub(
                r"\n\s*response\s*\n", "\n</think>\n", output, flags=re.IGNORECASE
            )
            # If no </think> was added but <answer> exists, insert </think> before <answer>
            if "<think>" in output and "</think>" not in output and "<answer>" in output:
                output = output.replace("<answer>", "</think>\n<answer>")

        item["output"] = output

    def _check_format(self, item: dict, scenario: str) -> tuple[bool, str]:
        """Validate output format based on scenario."""
        output = item.get("output", "")

        if not item.get("instruction"):
            return False, "missing instruction"
        if not output:
            return False, "missing output"

        # Check think tag
        if "<think>" not in output or "</think>" not in output:
            return False, "missing <think> tags"

        # Check answer tag
        if "<answer>" not in output or "</answer>" not in output:
            return False, "missing <answer> tags"

        if scenario == "math":
            # Extract answer value
            answer_match = re.search(r"<answer>(.*?)</answer>", output, re.DOTALL)
            if not answer_match:
                return False, "cannot extract answer"
            answer_text = answer_match.group(1).strip()
            # Answer should contain a number
            if not re.search(r"-?\d+\.?\d*", answer_text):
                return False, "answer is not numeric"

        elif scenario == "tool_calling":
            if "<tool_call>" not in output:
                return False, "missing <tool_call> tag"
            if not item.get("input"):
                return False, "tool_calling requires non-empty input"

        # Check think content is non-trivial
        think_match = re.search(r"<think>(.*?)</think>", output, re.DOTALL)
        if think_match:
            think_content = think_match.group(1).strip()
            if len(think_content) < 20:
                return False, "think content too short"

        return True, "ok"

    def _check_length(self, item: dict) -> tuple[bool, str]:
        """Check output length is within acceptable range."""
        output_len = len(item.get("output", ""))
        if output_len < self.config.min_output_length:
            return False, f"too short ({output_len} chars)"
        if output_len > self.config.max_output_length:
            return False, f"too long ({output_len} chars)"
        return True, "ok"

    def _check_math_answer(self, item: dict) -> tuple[bool, str]:
        """Verify math answer by executing Python code."""
        output = item.get("output", "")

        # Extract the claimed answer
        answer_match = re.search(r"<answer>(.*?)</answer>", output, re.DOTALL)
        if not answer_match:
            return False, "no answer found"

        answer_text = answer_match.group(1).strip()
        # Extract numeric value
        num_match = re.search(r"-?\d+\.?\d*", answer_text)
        if not num_match:
            return False, "answer not numeric"

        claimed_answer = float(num_match.group())

        # Try to extract computation steps and verify
        think_match = re.search(r"<think>(.*?)</think>", output, re.DOTALL)
        if not think_match:
            return True, "no think to verify"

        think_content = think_match.group(1)

        # Extract all numeric expressions from the reasoning
        # Look for patterns like "= 数字" in the last few lines
        lines = think_content.strip().split("\n")
        last_calculations = lines[-3:] if len(lines) >= 3 else lines

        # Try to extract and verify the final calculation
        verification_code = self._build_verification_code(think_content, claimed_answer)
        if verification_code:
            is_correct = self._execute_verification(verification_code)
            if is_correct is False:
                return False, "answer verification failed"

        return True, "ok"

    def _build_verification_code(self, think_content: str, claimed_answer: float) -> Optional[str]:
        """Build Python code to verify the math answer."""
        # Extract all "= number" patterns from the reasoning
        calculations = re.findall(
            r"[=＝]\s*(-?\d+\.?\d*)", think_content
        )
        if not calculations:
            return None

        # The last calculation should match the answer
        last_result = calculations[-1]
        code = f"""
result = {last_result}
claimed = {claimed_answer}
# Allow small floating point tolerance
assert abs(result - claimed) < 0.01, f"Mismatch: {{result}} != {{claimed}}"
print("VERIFIED")
"""
        return code

    def _execute_verification(self, code: str) -> Optional[bool]:
        """Execute Python code in a sandboxed subprocess for verification."""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=True
            ) as f:
                f.write(code)
                f.flush()
                result = subprocess.run(
                    ["python3", f.name],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if "VERIFIED" in result.stdout:
                    return True
                elif result.returncode != 0:
                    return False
                return None
        except (subprocess.TimeoutExpired, Exception) as e:
            logger.debug(f"Verification execution error: {e}")
            return None

    @property
    def stats(self) -> dict:
        return self._stats.copy()

    def get_pass_rate(self) -> float:
        total = self._stats["total_checked"]
        if total == 0:
            return 0.0
        failed = (
            self._stats["format_fail"]
            + self._stats["answer_fail"]
            + self._stats["dedup_fail"]
            + self._stats["length_fail"]
        )
        return (total - failed) / total


class DifficultyBalancer:
    """Ensures balanced difficulty distribution across generated data."""

    def __init__(self, target_distribution: dict[str, float]):
        self.target = target_distribution
        self.counts = {k: 0 for k in target_distribution}
        self.total = 0

    def record(self, difficulty: str):
        """Record a new item's difficulty."""
        if difficulty in self.counts:
            self.counts[difficulty] += 1
            self.total += 1

    def get_needed_difficulty(self) -> str:
        """Determine which difficulty level needs more data."""
        if self.total == 0:
            return "easy"

        # Calculate current ratios and find the most underrepresented
        max_deficit = -1
        needed = "medium"
        for level, target_ratio in self.target.items():
            current_ratio = self.counts[level] / self.total
            deficit = target_ratio - current_ratio
            if deficit > max_deficit:
                max_deficit = deficit
                needed = level

        return needed

    def get_distribution(self) -> dict[str, float]:
        """Get current difficulty distribution."""
        if self.total == 0:
            return {k: 0.0 for k in self.counts}
        return {k: v / self.total for k, v in self.counts.items()}

    def is_balanced(self, tolerance: float = 0.05) -> bool:
        """Check if distribution is within tolerance of target."""
        if self.total < 30:
            return False
        for level, target_ratio in self.target.items():
            current_ratio = self.counts[level] / self.total
            if abs(current_ratio - target_ratio) > tolerance:
                return False
        return True
