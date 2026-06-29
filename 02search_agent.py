from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tavily import TavilyClient


load_dotenv()

tavily = TavilyClient()

# custom langchain tool
@tool
def search(query:str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"Search for query {query}")
    return tavily.search(query=query)

llm = ChatOllama(model="qwen3.5:4b")
tools = [search]
agent = create_agent(model=llm, tools=tools)

def main():
    print("inside main function")
    result = agent.invoke({"messages": HumanMessage(content="What is weather in Sultanpur, India?")})
    print(result)
if __name__ == "__main__":
    main()
