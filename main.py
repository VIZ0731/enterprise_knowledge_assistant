# main.py
from agents.orchestrator import Orchestrator

def main():
    print("=" * 50)
    print("Enterprise Knowledge Assistant")
    print("=" * 50)
    orchestrator = Orchestrator()
    
    while True:
        try:
            query = input("\nYour question (or 'quit'): ")
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            response = orchestrator.process_query(query)
            print(f"\nAssistant: {response}")
            
        except KeyboardInterrupt:
            break
    
    print("\nGoodbye!")

if __name__ == "__main__":
    main()