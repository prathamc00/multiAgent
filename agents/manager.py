import os
import json
import sys
import asyncio
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from groq import Groq

from agents.researcher import ResearcherAgent
from agents.analyst import AnalystAgent
from models.schemas import UserTask, FinalResponse

load_dotenv()


class ManagerAgent:

    def __init__(self):
        self.client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )
        self.researcher = ResearcherAgent()
        self.analyst = AnalystAgent()

    def create_plan(self, task: UserTask):

        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": """
You are a manager agent responsible for coordinating other agents.

Analyze the user's request and decide what work is required.

Return ONLY valid JSON with:

{
    "needs_research": true or false,
    "needs_analysis": true or false
}
"""
                },
                {
                    "role": "user",
                    "content": task.query
                }
            ],
            response_format={"type": "json_object"}
        )

        return response.choices[0].message.content

    async def execute(self, task: UserTask):

        plan = self.create_plan(task)

        plan_data = json.loads(plan)

        print("\nManager Plan:")
        print(plan_data)

        research_results = None
        analysis = None

        if plan_data.get("needs_research"):

            print("\nManager → Researcher")

            research_results = await asyncio.wait_for(
                self.researcher.run(task.query),
                timeout=180
            )
            print(f"\nReceived {len(research_results)} research results.")

        if plan_data.get("needs_analysis") and research_results:

            print("\nManager → Analyst")

            analysis = self.analyst.analyze(
                research_results
            )

            print("\nAnalysis completed.")

        return analysis


if __name__ == "__main__":

    manager = ManagerAgent()

    task = UserTask(
        query="Compare LangGraph, CrewAI and AutoGen and recommend which one I should use."
    )

    result = asyncio.run(
        manager.execute(task)
    )

    print("\nRecommendation:")
    print(result.recommendation)

    print("\nReasoning:")
    print(result.reasoning)