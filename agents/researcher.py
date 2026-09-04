import os
import json
import asyncio
import sys
from pathlib import Path

# Add project root to sys.path so 'from models.schemas' works from any CWD
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from groq import Groq

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from models.schemas import ResearchResult

load_dotenv()

# MCP server path
MCP_SERVER_PATH = PROJECT_ROOT / "tools" / "mcp_server.py"


class ResearcherAgent:

    def __init__(self):

        self.client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        self.server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(MCP_SERVER_PATH)],
            cwd=str(PROJECT_ROOT),
        )

    async def get_mcp_tools(self):

        async with stdio_client(self.server_params) as (read, write):

            async with ClientSession(read, write) as session:

                await session.initialize()

                tools = await session.list_tools()

                return tools.tools

    def convert_mcp_tools_to_groq(self, mcp_tools):

        groq_tools = []

        for tool in mcp_tools:

            groq_tools.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                }
            })

        return groq_tools

    async def run(self, query: str):

        async with stdio_client(self.server_params) as (read, write):

            async with ClientSession(read, write) as session:

                await session.initialize()

                # Discover MCP tools
                mcp_tools = await session.list_tools()

                # Convert MCP tools to Groq format
                groq_tools = self.convert_mcp_tools_to_groq(
                    mcp_tools.tools
                )

                messages = [
                    {
                        "role": "system",
                        "content": """
You are a research agent.

Use the available tools to research the user's question.

Return ONLY valid JSON.

Return an object with a "results" field.

The "results" field must contain a list of research objects.

Each research object must contain exactly:

- framework: string
- description: string
- features: list of strings
- advantages: list of strings
- limitations: list of strings
- sources: list of strings
"""
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ]

                while True:

                    response = self.client.chat.completions.create(
                        model="openai/gpt-oss-20b",
                        messages=messages,
                        tools=groq_tools,
                        tool_choice="auto",
                    )

                    message = response.choices[0].message

                    # LLM has finished researching
                    if not message.tool_calls:

                        raw_output = message.content

                        research_data = json.loads(raw_output)

                        return [
                            ResearchResult(**item)
                            for item in research_data["results"]
                        ]

                    # Add assistant's tool-call message
                    messages.append(message)

                    # Execute every tool requested by the LLM
                    for tool_call in message.tool_calls:

                        tool_name = tool_call.function.name

                        arguments = json.loads(
                            tool_call.function.arguments
                        )

                        result = await session.call_tool(
                            tool_name,
                            arguments=arguments
                        )

                        tool_text = ""
                        if hasattr(result, "content") and result.content:
                            tool_text = "\n".join(
                                [c.text for c in result.content if hasattr(c, "text")]
                            )
                        else:
                            tool_text = str(result)

                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_text,
                        })


if __name__ == "__main__":

    researcher = ResearcherAgent()

    result = asyncio.run(
        researcher.run(
            "Research LangGraph and CrewAI and compare them."
        )
    )

    print("\nResearch Results:\n")

    for item in result:

        print(item)
        print()