from models.schemas import ResearchResult


result = ResearchResult(
    framework="LangGraph",
    description="Framework for building stateful agent workflows.",
    features=[
        "State management",
        "Graph-based workflows"
    ],
    advantages=[
        "Flexible",
        "Good control over workflows"
    ],
    limitations=[
        "Learning curve"
    ],
    sources=[
        "Official documentation"
    ]
)

print(result)