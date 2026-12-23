from dotenv import load_dotenv
load_dotenv()
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

def run_pipeline(source : str) -> dict:
    print("Starting AI Video Assistant...")
    with process_input(source) as chunks:
        transcript = transcribe_all(chunks)
    print(f"raw transcription (first 200 characters) {transcript[:200]}")

    title = generate_title(transcript)
    summary = summarize(transcript)
    action_items = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)

    rag_chain = build_rag_chain(transcript)
    return {
        "title" : title,
        "summary" : summary,
        "action_item" : action_items,
        "key_decisions" : decisions,
        "question" : questions,
        "rag_chain" : rag_chain
    }

if __name__ == "__main__":
    source = input("Enter YT URL or local file path: ").strip()
    result = run_pipeline(source)
    print("\n" + "=" * 60)
    print(f"Title : {result['title']}")
    print(f"\nSummary : \n {result['summary']}")
    print(f"\n Action Items\n {result['action_item']}")
    print(f"\n Key Decisions\n {result['key_decisions']}")
    print(f"\n Open Questions \n {result['question']}")
    print("=" * 60)
    print("\n Chat with your meeting (type 'exit to quit)")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n Assistant : {answer} \n")

