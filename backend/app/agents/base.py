from app.services.llm_service import llm_service
from typing import Optional
import json
import logging

logger = logging.getLogger(__name__)

class BaseAgent:
    
    """
    Base class for all startup analysis agents.
    Every agent inherits from this — common logic lives here.
    """
    
    agent_name: str = "base"
    display_name: str = "Base Agent"
    temperature: float = 0.7
    
    async def run(self, idea: str, context: Optional[dict] = None) -> dict:
        """
        Main entry point for every agent.
        Calls generate() then validate() then optionally reflect().
        """
        context = context or {}
        try:
            # Step 1 — Generate output
            result = await self.generate(idea, context)
            
            # Step 2 — Validate output structure
            result = self.validate(result)
            
            # Step 3 — Add metadata
            result["agent"] = self.agent_name
            result["status"] = "success"
            
            return result
        
        except json.JSONDecodeError as e:
            logger.error(f"{self.agent_name} JSON parse failed: {e}")
            return self._error_response(f"JSON parse error: {str(e)}")

        except Exception as e:
            logger.error(f"{self.agent_name} failed: {e}")
            return self._error_response(str(e))
        
    async def generate(self, idea: str, context: dict) -> str:
        """
        Generate raw LLM output.
        Override in subclasses.
        """
        raise NotImplementedError(f"{self.agent_name} must implement generate()")
    
    def validate(self, result: str) -> dict:
        """
        Override this to add custom validation.
        Default — just return as-is.
        """
        return result
    
    def _error_response(self, error_message: str) -> dict:
        """Return a standardized error response."""
        return {
            "agent": self.agent_name,
            "status": "error",
            "error": error_message,
            "summary": f"{self.display_name} encountered an error.",
        }
        
    def _build_context_string(self, context: dict) -> str:
        """
        Convert previous agents' outputs into a context string.
        This is how agents share information with each other.
        """
        if not context:
            return ""

        lines = ["\n\n--- Previous Agent Outputs (Use as context) ---"]
        for agent_name, output in context.items():
            if isinstance(output, dict):
                summary = output.get("summary", str(output)[:200])
            else:
                summary = str(output)[:200]
            lines.append(f"{agent_name.upper()}: {summary}")

        return "\n".join(lines)