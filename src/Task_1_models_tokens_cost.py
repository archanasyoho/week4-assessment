import csv
import json
from pathlib import Path
import tiktoken

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "task1_sample_texts.json"
REPORT_DIR = ROOT / "reports" / "Task_1"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PRICE_PER_MILLION = 2.00
OUTPUT_PRICE_PER_MILLION = 10.00

def estimate_cost(input_tokens, output_tokens, price_in, price_out):
    input_cost = (input_tokens / 1_000_000) * price_in
    output_cost = (output_tokens / 1_000_000) * price_out
    return input_cost + output_cost

def main():
    with DATA_FILE.open(encoding="utf-8") as file:
        texts = json.load(file)

    encoding = tiktoken.get_encoding("cl100k_base")
    results = []
    for text_type, text in texts.items():
        token_count = len(encoding.encode(text))
        word_count = len(text.split())
        results.append({
            "Text Type": text_type,
            "Words": word_count,
            "Tokens": token_count,
            "Words per Token": round(word_count / token_count, 4) if token_count else 0,
            "Fits 8K": "Yes" if token_count <= 8192 else "No",
            "Fits 128K": "Yes" if token_count <= 131072 else "No"
        })

    csv_path = REPORT_DIR / "task1_token_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    chats_per_day = 1000
    daily_input_tokens = chats_per_day * 1500
    daily_output_tokens = chats_per_day * 400
    daily_cost = estimate_cost(daily_input_tokens, daily_output_tokens,
                               INPUT_PRICE_PER_MILLION, OUTPUT_PRICE_PER_MILLION)
    monthly_cost = daily_cost * 30

    report_path = REPORT_DIR / "task1_results.txt"
    with report_path.open("w", encoding="utf-8") as file:
        file.write("WEEK 4 - TASK 1: MODELS, TOKENS AND COST\\n\\n")
        file.write("TOKEN COUNT RESULTS\\n")
        for row in results:
            file.write(f"{row['Text Type']}: words={row['Words']}, tokens={row['Tokens']}, "
                       f"words/token={row['Words per Token']}, 8K={row['Fits 8K']}, "
                       f"128K={row['Fits 128K']}\\n")
        file.write("\\nCOST ESTIMATE (USD)\\n")
        file.write(f"Chats per day: {chats_per_day}\\n")
        file.write(f"Daily input tokens: {daily_input_tokens:,}\\n")
        file.write(f"Daily output tokens: {daily_output_tokens:,}\\n")
        file.write(f"Input price per 1M tokens: ${INPUT_PRICE_PER_MILLION:.2f}\\n")
        file.write(f"Output price per 1M tokens: ${OUTPUT_PRICE_PER_MILLION:.2f}\\n")
        file.write(f"Daily cost: ${daily_cost:.2f}\\n")
        file.write(f"Monthly cost (30 days): ${monthly_cost:.2f}\\n")
        file.write("\\nNote: Pricing values are assumptions configured in this script.\\n")

    print("Task 1 token and cost outputs created.")
    print(f"Token results: {csv_path}")
    print(f"Cost results: {report_path}")

if __name__ == "__main__":
    main()
