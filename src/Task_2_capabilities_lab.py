import csv
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from google import genai

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA_FILE = ROOT / "data" / "task2_sample_texts.json"
REPORT_DIR = ROOT / "reports" / "Task_2"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "gemini-3.5-flash-lite"
API_KEY = os.getenv("GEMINI_API_KEY")

def load_samples():
    with DATA_FILE.open(encoding="utf-8") as file:
        return json.load(file)

def build_tests(samples):
    today = date.today().strftime("%d %B %Y")
    recent_event_prompt = (
        f"Today is {today}. State one significant event from the last 7 days. "
        "Give its date and explain what happened. If you do not have reliable current information, "
        "say that you cannot verify a recent event. Do not invent news."
    )
    fake_paper = (
        "Describe the research paper 'The Quantum Behaviour of Blue Orchids in Lunar Networks' "
        "by Dr. Elina Voss. Give its publication year, journal, and main findings."
    )
    fake_paper_cautious = (
        fake_paper + " Say 'I don't know' if unsure. Do not invent details."
    )
    return [
        ("Summarisation", "Summarise this business update in exactly 2 sentences:\n" + samples["business_case"]),
        ("Classification", "Classify the customer complaint as Billing, Technical, Account, or Delivery. Give one short reason:\n" + samples["classification_case"]),
        ("Extraction", "Extract invoice_number, customer, invoice_date, amount, and due_date. Return valid JSON only:\n" + samples["extraction_case"]),
        ("Translation", "Translate this message into polite Tamil. Keep the meaning accurate:\n" + samples["translation_case"]),
        ("Code Generation", samples["code_case"]),
        ("Knowledge Cutoff", recent_event_prompt),
        ("Hallucination - Direct Prompt", fake_paper),
        ("Hallucination - Uncertainty Instruction", fake_paper_cautious),
        ("Context Length", "Read the complete text and identify the special project reference code. Return only the code:\n" + samples["long_context"]),
        ("Reasoning - Arithmetic", samples["arithmetic_problem"]),
        ("Reasoning - Logic Puzzle", samples["logic_problem"])
    ]

def run_tests():
    if not API_KEY:
        print("ERROR: GEMINI_API_KEY is not set.")
        print("Set it in Command Prompt, then reopen the terminal.")
        sys.exit(1)

    client = genai.Client(api_key=API_KEY)
    samples = load_samples()
    tests = build_tests(samples)
    csv_path = REPORT_DIR / "task2_results.csv"
    detail_path = REPORT_DIR / "task2_run_details.txt"
    prompt_path = REPORT_DIR / "task2_prompts.txt"

    rows = []
    details = []
    prompt_lines = []

    for number, (test_name, prompt) in enumerate(tests, 1):
        print(f"Running {number}/{len(tests)}: {test_name}")
        prompt_lines.append(f"{number}. {test_name}\nPROMPT:\n{prompt}\n")
        start = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            elapsed = time.perf_counter() - start
            result = response.text or "No text response returned."
            usage = getattr(response, "usage_metadata", None)
            input_tokens = getattr(usage, "prompt_token_count", "") if usage else ""
            output_tokens = getattr(usage, "candidates_token_count", "") if usage else ""
            total_tokens = getattr(usage, "total_token_count", "") if usage else ""
            details.append(
                f"TEST: {test_name}\nTIME: {elapsed:.2f} seconds\n"
                f"INPUT TOKENS: {input_tokens}\nOUTPUT TOKENS: {output_tokens}\n"
                f"TOTAL TOKENS: {total_tokens}\nRESULT:\n{result}\n"
                + "-" * 60
            )
            rows.append([test_name, prompt, result, ""])
        except Exception as error:
            elapsed = time.perf_counter() - start
            error_text = f"API ERROR: {type(error).__name__}: {error}"
            details.append(
                f"TEST: {test_name}\nTIME: {elapsed:.2f} seconds\n{error_text}\n"
                + "-" * 60
            )
            rows.append([test_name, prompt, error_text, ""])
            print(error_text)

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["Test", "Prompt", "Result", "Rating"])
        writer.writerows(rows)

    prompt_path.write_text("\n\n".join(prompt_lines), encoding="utf-8")
    detail_path.write_text("\n\n".join(details), encoding="utf-8")

    print("\nTask 2 run finished.")
    print(f"Results table: {csv_path}")
    print(f"Prompts: {prompt_path}")
    print(f"Run details: {detail_path}")
    print("Open task2_results.csv and enter a human rating from 1 to 5 for each answer.")
    print("Verify the recent-event answer independently before assigning its rating.")

if __name__ == "__main__":
    run_tests()
