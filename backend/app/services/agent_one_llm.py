"""
LLM-backed section extraction for Agent 1.

This module uses the configured Meta Llama model through Hugging Face Inference
to split PDF windows into structured NAAC sections.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Protocol

from huggingface_hub import InferenceClient
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_fixed


SYSTEM_PROMPT = """
You are Agent 1 for a NAAC compliance ingestion system.
Your job is to read one sliding PDF window and return structured sections.

Rules:
- Return valid JSON only.
- Use this exact shape:
  {
    "carry_over_header": "header name",
    "sections": [
      {"section_header": "header", "content": "section content"}
    ]
  }
- Preserve official NAAC-style headings when present.
- If text continues from the active header, keep using that header.
- Do not create sections for page numbers, decorative labels, table captions, or short presentation text.
- Do not invent content.
- Merge lines that belong to the same section.
- If no new heading appears, place the text under the active header.
""".strip()


@dataclass
class ExtractedSection:
    """Structured section returned by the LLM extractor."""

    section_header: str
    content: str


@dataclass
class WindowExtractionResult:
    """Parsed LLM output for one sliding window."""

    carry_over_header: str
    sections: list[ExtractedSection]


class ChatCompletionClient(Protocol):
    """Minimal protocol for Hugging Face chat completion clients."""

    def chat_completion(self, *args, **kwargs): ...


class LlamaSectionExtractor:
    """Use Meta Llama 3.1 through Hugging Face Inference for Agent 1 sectioning."""

    def __init__(
        self,
        *,
        model_name: str,
        api_token: str,
        max_retries: int,
        retry_wait_seconds: int,
        client_factory: Callable[[], ChatCompletionClient] | None = None,
        timeout_seconds: int = 60,
    ) -> None:
        self.model_name = model_name
        self.api_token = api_token
        self.max_retries = max_retries
        self.retry_wait_seconds = retry_wait_seconds
        self.timeout_seconds = timeout_seconds
        self._client_factory = client_factory or self._default_client_factory
        self._client: ChatCompletionClient | None = None

    @property
    def client(self) -> ChatCompletionClient:
        """Lazily create the Hugging Face inference client."""
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    def extract_sections(self, *, window_text: str, active_header: str) -> WindowExtractionResult:
        """Extract structured sections from one sliding PDF window."""
        if not self.api_token or self.api_token == "hf_placeholder":
            raise ValueError("HUGGINGFACE_API_TOKEN must be configured for Agent 1 ingestion.")

        retry_loop = Retrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_fixed(self.retry_wait_seconds),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        )

        for attempt in retry_loop:
            with attempt:
                response = self.client.chat_completion(
                    model=self.model_name,
                    temperature=0.1,
                    max_tokens=1400,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Active header: {active_header}\n\n"
                                "Return JSON for this PDF window:\n"
                                f"{window_text}"
                            ),
                        },
                    ],
                )
                return self._parse_response(response, active_header)

        raise RuntimeError("Unreachable retry exhaustion in LlamaSectionExtractor.")

    def _default_client_factory(self) -> ChatCompletionClient:
        """Create the Hugging Face inference client."""
        return InferenceClient(
            model=self.model_name,
            provider="hf-inference",
            token=self.api_token,
            timeout=self.timeout_seconds,
        )

    def _parse_response(self, response: Any, active_header: str) -> WindowExtractionResult:
        """Parse the chat completion into validated structured sections."""
        message_content = response.choices[0].message.content

        if isinstance(message_content, list):
            message_content = "".join(str(part) for part in message_content)

        payload = json.loads(_extract_json_block(str(message_content)))
        carry_over_header = str(payload.get("carry_over_header") or active_header).strip() or active_header
        raw_sections = payload.get("sections", [])

        if not isinstance(raw_sections, list):
            raise ValueError("Agent 1 LLM response must include a sections list.")

        sections: list[ExtractedSection] = []
        for raw_section in raw_sections:
            if not isinstance(raw_section, dict):
                continue

            section_header = str(raw_section.get("section_header", "")).strip()
            content = str(raw_section.get("content", "")).strip()

            if not section_header or not content:
                continue

            sections.append(ExtractedSection(section_header=section_header, content=content))

        if not sections:
            raise ValueError("Agent 1 LLM response did not yield any valid sections.")

        return WindowExtractionResult(
            carry_over_header=carry_over_header,
            sections=sections,
        )


def _extract_json_block(content: str) -> str:
    """Extract the first JSON object from an LLM response string."""
    start_index = content.find("{")
    end_index = content.rfind("}")

    if start_index == -1 or end_index == -1 or end_index <= start_index:
        raise ValueError("Agent 1 LLM response did not contain valid JSON.")

    return content[start_index : end_index + 1]
