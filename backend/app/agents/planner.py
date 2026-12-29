from app.agents.base import BaseAgent
from app.services.llm_service import llm_service

class PlannerAgent(BaseAgent):
    
    """
    Planner Agent — breaks startup idea into structured research tasks.
    First agent to run — sets direction for all other agents.
    """
    
    agent_name:str = "planner"
    display_name:str = "Planner Agent"
    temperature:float = 0.5
    
    SYSTEM_PROMPT = """
You are a senior startup strategist with 20 years of experience 
building and advising startups in India and globally.

Your job is to analyze a startup idea and break it down into 
a structured research plan that other specialist agents will execute.

Always consider:
- Indian market context (regulations, culture, infrastructure)
- Competitive landscape
- Technical feasibility
- Business model viability
- Funding potential

Be specific, actionable, and realistic.
"""

    async def generate(self, idea: str, context: dict) -> dict:
            """Break startup idea into structured research tasks."""

            output_format = {
                "startup_name": "Suggested startup name",
                "one_liner": "One sentence description of the startup",
                "problem_statement": "Clear problem being solved",
                "solution": "How the startup solves it",
                "target_market": "Primary target market",
                "research_tasks": [
                    "Specific task 1 for research agent",
                    "Specific task 2 for competitor agent",
                    "Specific task 3 for finance agent"
                ],
                "key_assumptions": [
                    "Assumption 1 that needs validation",
                    "Assumption 2 that needs validation"
                ],
                "summary": "2-3 sentence executive summary of the plan"
            }
            
            result = await llm_service.generate_structured(
                system_prompt=self.SYSTEM_PROMPT,
                user_prompt=f"""
    Analyze this startup idea and create a research plan:
    "{idea}"

    Provide structured analysis following the exact JSON format.
    Focus on the Indian market context.
    """,
                output_format=output_format,
                temperature=self.temperature
            )
            return result
    
    def validate(self, result: dict) -> dict:
        """Ensure required fields exist."""
        required = ["startup_name", "problem_statement", "solution", "summary"]
        for field in required:
            if field not in result:
                result[field] = f"[{field} not provided]"
        return result
    
# Module-level instance
planner_agent = PlannerAgent()

