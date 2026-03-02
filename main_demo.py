from core.ollama_client import OllamaClient
from core.rag_engine import LexingRAGEngine


def main() -> None:
    rag = LexingRAGEngine()
    llm = OllamaClient()

    question = "What is this project about?"
    context = rag.query_context(question)
    answer = llm.chat_with_rag(question, context)

    print("question:", question)
    print("context:", context[:400])
    print("answer:", answer)


if __name__ == "__main__":
    main()
