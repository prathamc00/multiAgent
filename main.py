import asyncio

from agents.researcher import ResearcherAgent
from agents.analyst import AnalystAgent


async def main():

    query = "Compare LangGraph, CrewAI and AutoGen and recommend which one I should use."

    researcher = ResearcherAgent()
    analyst = AnalystAgent()

    research_results = await researcher.run(query)

    analysis = analyst.analyze(research_results)

    print("\nRecommendation:")
    print(analysis.recommendation)

    print("\nReasoning:")
    print(analysis.reasoning)

    print("\nComparison:")
    for framework, summary in analysis.comparison.items():
        print(f"- {framework}: {summary}")

    print("\nConfidence:")
    print(analysis.confidence)


if __name__ == "__main__":
    asyncio.run(main())