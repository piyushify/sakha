from brain.safe_calculator import calculate
from memory.store import remember, recall, save_message, search_messages

HELP = """
Commands:
remember <text> Save a memory
recall [keyword] Search saved memories
calc <expression> Calculate a math expression
history <keyword> Search saved conversation messages
help Show commands
exit Quit Sakha
"""

def main():
    print("Sakha - local development companion")
    print("This is the first tool interface, not the language model.")
    print(HELP)

    while True:
        try:
            line = input("you>").strip()
        except (EOFError, KeyboardInterupt):
            print("\nSakha session ended.")
            break

        if not line:
            continue
        
        command, _, argument = line.partition(" ")
        command = command.lower()
        argument = argument.strip()

        try:
            if command == "exit":
                print("Sakha session ended.")
                break

            elif command == "help":
                print(HELP)

            elif command == "remember":
                remember(argument)
                print("Saved to local memory.")

            elif command == "recall":
                results = recall(argument)
                for item in results:
                    print(f"[{item['id']}] {item['content']}")
                if not results:
                    print("No matching memories.")

            elif command == "calc":
                print(calculate(argument))

            elif command == "history":
                result = search_messages(argument)
                for item in results:
                    print(f"[{item['role']}] {item['content']}")
                if not results:
                    print("No matching messages.")

            else:
                print("Unknown command. Type 'help'.")

        except Exception as error:
            print(f"Could not complete that request: {error}")

if __name__=="__main__":
    main()