from dotenv import load_dotenv

# We're going to start running the graph with a HumanMessage input
from langchain_core.messages import HumanMessage


# MessagesState is a simple object that has the dictionary of the key "messages"
"""
class MessagesState(TypedDict):
  messages: Annotated[list[AnyMessage], add_messages]
"""

# A StateGraph is the most generic graph we can have!
# it can receive any state object that we want to give it
# This is how we're going to initialize our graph
from langgraph.graph import MessagesState, StateGraph, END

# Import the run_agent_reasoning_node and tool_node
from nodes import run_agent_reasoning_node, tool_node

# load environment variables from .env file
load_dotenv()

#######################
# NODE NAME CONSTANTS #
#######################

AGENT_REASON = "agent_reason"
ACT = "act"

# This will be used to reference the last message between the user and the agent
# The last message will me at the -1 index
LAST = -1

#########
# NODES #
#########

builder = StateGraph(state_schema=MessagesState)
builder.add_node(AGENT_REASON, run_agent_reasoning_node)
builder.add_node(ACT, tool_node)

#########
# EDGES #
#########

# This defines an edge from the START node to AGENT_REASON
builder.set_entry_point(AGENT_REASON)
builder.add_edge(ACT, AGENT_REASON)

#####################
# CONDITIONAL EDGES #
#####################

def should_continue(state: MessagesState) -> str:
  if not state["messages"][LAST].tool_calls:
    return END
  return ACT

builder.add_conditional_edges(AGENT_REASON, should_continue, {
  END: END,
  ACT: ACT
})

###############
# BUILD GRAPH #
###############

graph = builder.compile()

###################
# VISUALIZE GRAPH #
###################

# This prints the graph visualization in the console using mermaid syntax
# We can paste this mermaid code in the mermaid live editor (https://mermaid.live/) to see the graph visualization
print(graph.get_graph().draw_mermaid())

# This prints the graph visualization in the console using ascii characters
# Note: you need to install Gandalf to view the graph visualization
print(graph.get_graph().draw_ascii())

# This saves the graph visualization as a png file
with open("ReAct Agent Executor.png", "wb") as f:
  f.write(graph.get_graph().draw_mermaid_png())

if __name__ == "__main__":
  print("Hello ReAct LangGraph with Function Calling")
  response = graph.invoke({"messages": [HumanMessage(content="What is the temperature in Tokyo? List it and then triple it")]})
  print(response["messages"][LAST].content)