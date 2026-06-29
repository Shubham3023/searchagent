import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tavily import TavilyClient
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_tavily import TavilySearch

load_dotenv()
google_api_key = os.environ.get("GOOGLE_API_KEY")

tavily = TavilyClient()

## Custom search tool
# @tool
# def search(query:str) -> str:
#     """
#     Tool that searches over internet
#     Args:
#         query: The query to search for
#     Returns:
#         The search result
#     """
#     print(f"Search agent is runnig with query: {query}")
#     return tavily.search(query=query)



# Model from ollama
llm = ChatOllama(model= "qwen3.5:4b")
#llm = ChatGoogleGenerativeAI(model="gemini-3.1-pro-preview", api_key=google_api_key)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)

def main():
    print("inside main function running the agent")
    result = agent.invoke({"messages":HumanMessage(content="Search for 2 job postings for Data scientist in Bengaluru on linkedin and list the job details details.")})
    print(result)

if __name__ == "__main__":
    main()