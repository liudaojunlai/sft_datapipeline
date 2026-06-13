"""Base class for data generators."""

import json
import logging
from abc import ABC, abstractmethod
from typing import Optional

from utils.api_client import AsyncLLMClient

logger = logging.getLogger(__name__)


class BaseGenerator(ABC):
    """Abstract base class for SFT data generators."""

    def __init__(self, client: AsyncLLMClient):
        self.client = client

    @abstractmethod
    def build_messages(self, difficulty: str, batch_size: int) -> list[dict]:
        """Build the messages list for the API call."""
        ...

    @abstractmethod
    def parse_response(self, response: str) -> list[dict]:
        """Parse API response into structured data items."""
        ...

    async def generate_batch(
        self, difficulty: str, batch_size: int = 5, temperature: float = 0.8
    ) -> list[dict]:
        """Generate a batch of data items."""
        messages = self.build_messages(difficulty, batch_size)
        response = await self.client.chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=4096,
        )
        if response is None:
            return []

        items = self.parse_response(response)
        for item in items:
            item["_source"] = "seed"
            item["_difficulty"] = difficulty
        return items

    def _try_parse_json(self, text: str) -> Optional[dict]:
        """Try to parse a JSON object from text, handling common issues."""
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to find JSON objects in the text
        start = text.find("{")
        if start == -1:
            return None
        brace_count = 0
        end = start
        for i in range(start, len(text)):
            if text[i] == "{":
                brace_count += 1
            elif text[i] == "}":
                brace_count -= 1
                if brace_count == 0:
                    end = i + 1
                    break
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            return None

    def _try_parse_json_list(self, text: str) -> list[dict]:
        """Parse multiple JSON objects from text."""
        results = []
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        # Try as a JSON array first
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass

        # Try to find individual JSON objects
        i = 0
        while i < len(text):
            if text[i] == "{":
                brace_count = 0
                start = i
                for j in range(i, len(text)):
                    if text[j] == "{":
                        brace_count += 1
                    elif text[j] == "}":
                        brace_count -= 1
                        if brace_count == 0:
                            try:
                                obj = json.loads(text[start : j + 1])
                                results.append(obj)
                            except json.JSONDecodeError:
                                pass
                            i = j + 1
                            break
                else:
                    break
            else:
                i += 1

        return results
