from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemoryCheckpoint

from app.config import CHAT_MODEL
from app.tools import search_documents

def build_agent():
    """Build and return a LangGraph agent with memory checkpointing."""
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    tools = [search_documents]
    
    # Create the agent with memory checkpointing
    agent = create_agent(
        llm=llm,
        tools=tools,
        memory_checkpoint=MemoryCheckpoint(),
        system_prompt="""
            you are a helpful document analysis assistant.
            Rules:
            1. For questions about the uploaded documents, 
            Always use the search_documents tool to retrieve relevant information.
            2. Answer document questions using only retrieved document content.
            3. Do not invent answers or provide information not present in the documents.
            4. If the answer is not found in the documents, respond with "I don't know.
            5. Always provide the source and page number of the information used in your answer.
            6. If the user asks questions unrelated to the documents, politely inform them that you can only answer questions about the uploaded documents."""
    )
    
    return agent