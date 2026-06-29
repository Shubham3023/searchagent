import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tavily import TavilyClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from typing import List
from pydantic import BaseModel, Field

load_dotenv()
google_api_key = os.environ.get("GOOGLE_API_KEY")

tavily = TavilyClient()

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="The url of the source")

class AgentResponse(BaseModel):
    """Schema for the agent response with answer and sources"""
    answer:str = Field(description="The agent's answer to the query")
    sources: List[Source] =Field(default_factory=list, description="The lsit of sources used to generate the answers")

# Model from ollama
llm = ChatOllama(model= "qwen3.5:4b")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    print("inside main function running the agent")
    result = agent.invoke({"messages":HumanMessage(content="Search for 2 job postings for Data scientist in Bengaluru on linkedin and list the job details details.")})
    print(result)

if __name__ == "__main__":
    main()