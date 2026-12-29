# app/services/llm_service.py
import json
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.core.config import settings
from app.llm import get_llm_chain, invoke_with_fallback


class LLMService:

    def __init__(self):
        self.llm: BaseChatModel | None = None

    def _get_llms(
        self,
        temperature: Optional[float] = None,
    ) -> tuple[BaseChatModel, ...]:
        if temperature is None:
            temperature = (
                settings.ANTHROPIC_TEMPERATURE
                if settings.ANTHROPIC_TEMPERATURE is not None
                else 0.7
            )
        llms = get_llm_chain(temperature, max_output_tokens=2048)
        if temperature == 0.7:
            self.llm = llms[0]
        return llms

    def _get_llm(self, temperature: Optional[float] = None) -> BaseChatModel:
        """
        Return an LLM client at the requested temperature.
        Each agent sets its own `temperature` class attribute
        (e.g. finance=0.2 for precision, pitch=0.8 for persuasive copy),
        and that value is what actually gets used here.
        """
        if temperature is None and self.llm is not None:
            return self.llm
        return self._get_llms(temperature)[0]

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        as_json: bool = False
    ) -> str:
        """
        Core generation method.
        Combines system prompt + user prompt and returns LLM response.
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        if as_json:
            messages.append(
                HumanMessage(
                    content="Respond ONLY with valid JSON. No markdown, no explanation."
                )
            )

        def extract_text(response: BaseMessage) -> str:
            content = getattr(response, "content", None)
            if not isinstance(content, str):
                raise TypeError("The model returned a non-text response.")
            return content

        return await invoke_with_fallback(
            self._get_llms(temperature),
            messages,
            operation="text generation",
            transform=extract_text,
        )

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_format: dict,
        temperature: Optional[float] = None
    ) -> dict:
        """
        Generate structured JSON output at the given temperature.
        Used by agents that need predictable, parseable responses.
        Falls back to a low, precise default if no temperature is passed.
        """
        format_instruction = f"""
You MUST respond with ONLY a valid JSON object.
No markdown code blocks, no explanation text.
Follow this exact structure:
{json.dumps(output_format, indent=2)}
"""
        full_system = system_prompt + "\n\n" + format_instruction

        default_temperature = (
            settings.ANTHROPIC_TEMPERATURE
            if settings.ANTHROPIC_TEMPERATURE is not None
            else 0.2
        )
        def parse_json(response: BaseMessage) -> dict:
            content = getattr(response, "content", None)
            if not isinstance(content, str):
                raise TypeError("The model returned a non-text response.")
            content = content.strip()
            if content.startswith("```"):
                content = content.split("```", 1)[1]
                if content.startswith("json"):
                    content = content[4:]
            return json.loads(content.strip())

        return await invoke_with_fallback(
            self._get_llms(
                temperature if temperature is not None else default_temperature
            ),
            [
                SystemMessage(content=full_system),
                HumanMessage(content=user_prompt),
            ],
            operation="structured text generation",
            transform=parse_json,
        )


# Singleton instance — shared across the entire app
llm_service = LLMService()
