import os

from dotenv import load_dotenv
from tavily import TavilyClient
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Research Tools")

tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)


@mcp.tool()
def search_web(query: str) -> str:
    """
    Search the web for information.
    """

    response = tavily.search(
        query=query,
        max_results=3
    )

    snippets = []
    for item in response.get("results", []):
        title = item.get("title", "")
        content = item.get("content", "")
        snippets.append(f"Title: {title}\nSummary: {content}")

    return "\n\n".join(snippets)


if __name__ == "__main__":
    mcp.run()