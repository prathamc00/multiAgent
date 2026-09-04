import sys

# Ensure UTF-8 output encoding for Windows consoles
sys.stdout.reconfigure(encoding='utf-8')

from agents.researcher import ResearcherAgent

researcher = ResearcherAgent()

result = researcher.research(
    "Explain what LangGraph is and list its main features."
)

print(result)