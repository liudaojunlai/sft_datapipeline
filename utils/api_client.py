"""API client using requests library (compatible with this API endpoint)."""

import asyncio
import logging
import random
import time
from typing import Optional

import requests

from config import APIConfig

logger = logging.getLogger(__name__)


class AsyncLLMClient:
    """Client using requests lib wrapped with asyncio.to_thread for async compatibility."""

    def __init__(self, config: APIConfig):
        self.config = config
        self.semaphore = asyncio.Semaphore(config.max_concurrency)
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        })
        self._request_count = 0
        self._error_count = 0
        self._total_tokens = 0

    async def close(self):
        self._session.close()

    async def chat_completion(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        response_format: Optional[dict] = None,
    ) -> Optional[str]:
        """Send a chat completion request with retry logic."""
        async with self.semaphore:
            return await asyncio.to_thread(
                self._sync_request_with_retry,
                messages, temperature, max_tokens, response_format
            )

    def _sync_request_with_retry(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        response_format: Optional[dict],
    ) -> Optional[str]:
        """Execute request with exponential backoff retry."""
        url = f"{self.config.base_url}/chat/completions"

        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format

        for attempt in range(self.config.max_retries):
            try:
                resp = self._session.post(
                    url, json=payload, timeout=self.config.timeout
                )

                if resp.status_code == 200:
                    data = resp.json()
                    self._request_count += 1
                    usage = data.get("usage", {})
                    self._total_tokens += usage.get("total_tokens", 0)
                    return data["choices"][0]["message"]["content"]

                elif resp.status_code == 429:
                    delay = self._backoff_delay(attempt)
                    logger.warning(f"Rate limited, waiting {delay:.1f}s (attempt {attempt+1})")
                    time.sleep(delay)

                elif resp.status_code >= 500:
                    delay = self._backoff_delay(attempt)
                    logger.warning(f"Server error {resp.status_code}, body={resp.text[:300]}, retrying in {delay:.1f}s")
                    time.sleep(delay)

                else:
                    logger.error(f"API error {resp.status_code}: {resp.text[:200]}")
                    self._error_count += 1
                    return None

            except requests.Timeout:
                delay = self._backoff_delay(attempt)
                logger.warning(f"Timeout, retrying in {delay:.1f}s (attempt {attempt+1})")
                time.sleep(delay)

            except requests.ConnectionError as e:
                delay = self._backoff_delay(attempt)
                logger.warning(f"Connection error, retrying in {delay:.1f}s (attempt {attempt+1})")
                time.sleep(delay)

            except Exception as e:
                delay = self._backoff_delay(attempt)
                logger.warning(f"Unexpected error: {e}, retrying in {delay:.1f}s")
                time.sleep(delay)

        self._error_count += 1
        logger.error(f"All {self.config.max_retries} retries exhausted")
        return None

    def _backoff_delay(self, attempt: int) -> float:
        """Calculate exponential backoff delay with jitter."""
        delay = self.config.base_retry_delay * (2 ** attempt)
        jitter = random.uniform(0, delay * 0.1)
        return min(delay + jitter, 60.0)

    async def get_embedding(self, text: str) -> Optional[list[float]]:
        """Skip embedding for this API."""
        return None

    @property
    def stats(self) -> dict:
        return {
            "total_requests": self._request_count,
            "total_errors": self._error_count,
            "total_tokens": self._total_tokens,
            "success_rate": (
                self._request_count / (self._request_count + self._error_count)
                if (self._request_count + self._error_count) > 0
                else 0
            ),
        }
