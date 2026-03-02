# The nodes file will hold the implementation of the LangGraph nodes

from dotenv import load_dotenv

# MessagesState is a simple object that has the dictionary of the key "messages"
"""
class MessagesState(TypedDict):
  messages: Annotated[list[AnyMessage], add_messages]
"""
from langgraph.graph import MessagesState

# This is a very cool class that saves us a tons of work!
# It's a node in LangGraph that we can invoke. It checks the last message in the state's message attribute
# then it check if there are any tool calls that were decided by the LLM
#
# If there are tool calls decided by the LLM, it's going to execute those tools for us!
# It can event do this in parallel
from langgraph.prebuilt import ToolNode

# Import the LLM with the binded tools and the tools list
from react import llm_with_tools, tools

# load environment variables from .env file
load_dotenv()

#################################
# REASONING ENGINE OF THE AGENT #
#################################

# The reasoning engine is a node that receives our message and decide if it can answer it
# of it it needs to invoke a tool (it determines the arguments to input into the tool)
SYSTEM_MESSAGE = """
You are a helpful assistant that can use tools to answer question.
"""

def run_agent_reasoning_node(state: MessagesState) -> MessagesState:
  """
  Run the agent reasoning node.
  """
  messages = state["messages"]

  # RECALL: the LLM returns an AIMessage
  response = llm_with_tools.invoke([
    {
      "role": "system",
      "content": SYSTEM_MESSAGE
    },
    # messages is a list of messages List[Messages]
    # the asterik is unpacking the messages out of the list
    *messages
  ])

  # RECALL: MessagesState has the add_messages reducer which APPENDS to the messages attribute in the state
  return {"messages": [response]}

#############
# TOOL NODE #
#############

# The tool node will examine the state and check the last message and execute the relevant tool if there's a tool call
#
# The tool node does a lot of heavy lifting:
# (1) It can run tools in parallel
# (2) It can run tools in streaming mode
tool_node = ToolNode(tools)










#####################################################################
# THIS IS HOW WE CREATED A CUSTOM MessageGraph (just for reference) #
# We don't need to use this because we're using MessagesState       #
#####################################################################

# TypedDict is a type dictionary which creates a structured dictionary with hints for keys and values,
# which can be used for type checking and better code readability
#
# We'll use this to define our state schema for our LangGraph graph
# We need this because LangGraph needs types state definitions to know which data flows in to and out of the graph

# Annotated is a way to add metadata to types hints, which can be used for validation, serialization, etc.
from typing import TypedDict, Annotated

# The BaseMessage is the abstract base class for all message types in LangChain
# We're going to be using it as a type hint for the messages list in our state schema
# This ensures saftey for different message types (HumanMessage, AIMessage, SystemMessage, etc.)
#
# The HumanMessage represents a message sent by a user
# We want this because for specific messages, we want to distingish between the user content from the ai responses
from langchain_core.messages import BaseMessage

# add_messages is a LangGraph reducer function that APPENDS to the existing messages list in the state, instead of replacing it
# This is very useful for our use case because we want to maintain a history of all the messages that we had with the LLM
from langgraph.graph.message import add_messages

# This is the data structure that every node in our graph will have access to
# Note: this is NOT the imported MessageGraph from langgraph.graph, this is just a custom state schema that we created for our graph
# NOTE: the state is simply a dictionary that holds all the information about the execution, and it can be modified and updated by every node in the graph
class MessageGraph(TypedDict):
  # The messages list will hold all the messages that were generated so far by us and the LLM
  # and this will be the "history" that we feed into the MessagesPlaceholder in our prompts
  #
  # We want to append messages to the messages list in our state, instead of replacing them
  # (1) Annotated is metadata that tells LangGraph how to handle state updates. In this case, it's telling LangGraph to use the add_messages reducer function
  # (2) add_messages is a reducer function that tells LangGraph to append to the existing messages list, instead of replacing it
  #
  # Note: a reducer function is general terminology in LangGraph which tells it how to update the state
  # This is LangGraph's key advantages when it comes to flexibility
  messages: Annotated[list[BaseMessage], add_messages]



