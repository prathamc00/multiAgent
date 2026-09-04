import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


server_params = StdioServerParameters(
    command="python",
    args=["tools/mcp_server.py"],
)


async def main():

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            # Start MCP session
            await session.initialize()

            # Ask server what tools it provides
            tools = await session.list_tools()

            print("Available tools:")

            for tool in tools.tools:
                print(f"- {tool.name}")
                print(f"  Description: {tool.description}")

            # Call the MCP tool
            result = await session.call_tool(
                "search_web",
                arguments={
                    "query": "LangGraph"
                }
            )

            print("\nTool result:")
            print(result)


if __name__ == "__main__":
    asyncio.run(main())