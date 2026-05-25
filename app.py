from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchian_groq import ChatGroq

from mcp-use import MCPAgent, MCPClient
import os


async def run_memory_chat():
    """Run a memory chat using MCPAgent's built in conversation memory."""

    load_dotenv()
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

    config_file = browser_mcp.json

    print("Starting memory chat...")

    #Create MCP client
    mcp_client = MCPClient.from_config_file(config_file)
    llm = ChatGroq(model="qwen-qwq-32b")

    #create Agent with built in memory
    agent = MCPAgent(
        llm=llm,
        mcp_client=mcp_client,
        memory_enabled=True,
        max_steps=15,
    )

    print("---Interactive MCP chat---")
    print("Type 'exit' to end the chat.")
    print("Type 'clear' to clear the memory.")


    try:
        while True:
            user_input = input("\nYou: ")

            #Exit if user wants to end the chat
            if user_input.lower() == ["exit", "quit"]:
                print("Exiting chat...")
                break

            #Clear memory if user wants to clear it
            if user_input.lower() == "clear":
                agent.clear_conversation_history()
                print("Memory cleared.")
                continue

            #Get response from agent
            print("\nAssistant: ", end="", flush=True)

            try:
                response = await agent.run(user_input)
                print(response)
            except Exception as e:
                print(f"Error: {e}")
    
    finally:
        if client and client.sessions:
            await client.close_all_sessions()


if __name__ == "__main__":
    asyncio.run(run_memory_chat())