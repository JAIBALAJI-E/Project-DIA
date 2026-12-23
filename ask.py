"""Terminal version of the assistant. Uses Ollama."""
from assistant import Library, prepare_reply
from models import AssistantServiceError, OllamaEngine, default_model, ollama_status
from safety import EMERGENCY_MESSAGE


def main() -> None:
    status = ollama_status()
    name = default_model(status.chat_models)
    if not name:
        print("Ollama is not running." if not status.running else "No chat model is installed.")
        print("Open Ollama and run: ollama pull llama3.1:8b")
        return
    library, engine, history = Library(), OllamaEngine(name), []
    print(f"\nHealthcare Assistant ready ({name}). Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        reply = prepare_reply(question, history, library, engine)
        if reply.emergency:
            print("\n" + EMERGENCY_MESSAGE.replace("**", ""))
        if reply.warning:
            print(f"\nNote: {reply.warning}")
        print("\nAssistant: ", end="")
        answer = ""
        try:
            for piece in reply.stream:
                answer += piece
                print(piece, end="", flush=True)
        except AssistantServiceError as error:
            print(f"\n{error}\n")
            continue
        if not reply.crisis:
            print("\n\nSources:", "; ".join(reply.sources) or "general health knowledge")
        print("Educational information only, not a diagnosis.\n")
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    main()
