import json
import os
import sys
from pathlib import Path

# Add project root to sys.path so imports like 'from models.schemas' work from any CWD
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from groq import Groq
from dotenv import load_dotenv

from models.schemas import ResearchResult, AnalysisResult


load_dotenv()


class AnalystAgent:

    def __init__(self):
        self.client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

    def analyze(
        self,
        research_results: list[ResearchResult]
    ) -> AnalysisResult:

        research_data = [
            result.model_dump()
            for result in research_results
        ]

        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": """
You are an analyst agent.

Analyze the research provided and return ONLY valid JSON.

The JSON must contain exactly these fields:
- recommendation: string
- reasoning: string
- comparison: object where each key is a framework name and each value is a comparison summary
- confidence: number between 0 and 1
"""
                },
                {
                    "role": "user",
                    "content": json.dumps(research_data)
                }
            ],
            response_format={"type": "json_object"}
        )

        raw_output = response.choices[0].message.content

        analysis_data = json.loads(raw_output)

        return AnalysisResult(**analysis_data)


if __name__ == "__main__":

    research = [
        ResearchResult(
            framework="LangGraph",
            description="Graph-based framework for building stateful LLM workflows.",
            features=["state", "graphs", "loops"],
            advantages=["flexible", "good control flow"],
            limitations=["more complex to learn"],
            sources=["example.com"]
        ),
        ResearchResult(
            framework="CrewAI",
            description="Framework for orchestrating role-based AI agents.",
            features=["agents", "tasks", "crews"],
            advantages=["easy multi-agent setup"],
            limitations=["less low-level control"],
            sources=["example.com"]
        )
    ]

    analyst = AnalystAgent()

    result = analyst.analyze(research)

    print("\nAnalysis:\n")
    print(result)