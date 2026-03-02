# This will hold our reasoning engine that decided which tool to call

from dotenv import load_dotenv

# Import the @tool decorator, this helps us create a tool from our functions
from langchain_core.tools import tool

# AI Model
from langchain_openai import ChatOpenAI

# The TavilySearch class is a LangChain tool that runs the Tavily search engine on queries we provide it
from langchain_tavily import TavilySearch

# load environment variables from .env file
load_dotenv()

#########
# TOOLS #
#########

# By adding the @tool decorator, it turns this function into a LangChain tool!
@tool
def triple(num: float) -> float:
  """
  param num: a number to triple
  returns: the triple of the input number
  """
  return float(num) * 3

# Now we grant the agent/llm access to these tools for it to call
tools = [TavilySearch(max_results=1), triple]

# How does the LLM decides which tool to call?
#
# It by the ReAct algorithm and the ReAct prompt. It's a very fancy and complex prompt that is a derivative
# from the ReAct paper to help leverage the LLM's reasoning capabilities
#
# In the early days, people used this special prompt to leverage the LLMs to decide which tools to call
#
# Now we have better ways to do this:
# Function Calling is a feature in most modern LLMs today that allow us to give the LLM the definitions,
# instructions, and details of the tool we give it
#
# In the response, the LLM returns whether we need to call the tool function with the arguments it needs
#
# NOTE: we're offloading the task of choosing the correct tool to the LLM vendor, and we don't need to
# handle the parsing like we did from before, because the LLM does it for us!

# Function Calling
llm_with_tools = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)