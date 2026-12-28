from app.agent import build_agent

def main():
    """Main function to run the agent."""
    agent = build_agent()
    config = {
        "configurable":{
            "thread_id": "rag-session-1"
            }
        }
    print("Agent is ready. You can now interact with it.")
    print("Type 'exit' or 'quit' to end the session.")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting the agent. Goodbye!")
            break
        if not user_input.strip():
            print("Please enter a valid question or command.")
            continue
        try:
            response = agent.invoke(
                {"message": [{
                    "role": "user",
                    "content": user_input
                }]
                 }, config=config
                 )
            for message in response["message"]:
                if getattr(message, "role", None):
                    for call in message.tool_calls:
                        print(f"Tool Call: {call.tool_name} with input: {call.input}")
            print(f"\nAgent: {response['message'][-1].content}\n")
        
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()