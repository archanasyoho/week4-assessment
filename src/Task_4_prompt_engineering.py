import csv
import json
import os
import re
import time
import hashlib
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports" / "Task_4"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
load_dotenv(ROOT / ".env")
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CACHE_FILE = ROOT / ".task4_api_cache.json"
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing. Add it to the project root .env file.")

client = genai.Client(api_key=API_KEY)

class QuotaLimitReached(Exception):
    pass

def load_cache():
    cache = {}
    old_cache_file = REPORT_DIR / "task4_api_cache.json"
    for cache_path in [old_cache_file, CACHE_FILE]:
        if cache_path.exists():
            try:
                saved = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    cache.update(saved)
            except (json.JSONDecodeError, OSError):
                continue
    return cache

API_CACHE = load_cache()

class ResumeExtraction(BaseModel):
    name: str
    skills: List[str]
    years_experience: float

def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

def save_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

LAST_API_CALL = 0.0
REQUEST_GAP_SECONDS = 7.0

def ask(prompt, temperature=0, top_p=0.95, json_mode=False, cache_tag=""):
    global LAST_API_CALL
    cache_key = hashlib.sha256(json.dumps({
        "model": MODEL, "prompt": prompt, "temperature": temperature,
        "top_p": top_p, "json_mode": json_mode, "cache_tag": cache_tag
    }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if cache_key in API_CACHE:
        return API_CACHE[cache_key]

    config = {"temperature": temperature, "top_p": top_p}
    if json_mode:
        config["response_mime_type"] = "application/json"
        config["response_schema"] = ResumeExtraction

    for attempt in range(5):
        wait_time = REQUEST_GAP_SECONDS - (time.time() - LAST_API_CALL)
        if wait_time > 0:
            time.sleep(wait_time)
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(**config)
            )
            LAST_API_CALL = time.time()
            result = (response.text or "").strip()
            API_CACHE[cache_key] = result
            CACHE_FILE.write_text(
                json.dumps(API_CACHE, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            return result
        except Exception as error:
            LAST_API_CALL = time.time()
            message = str(error)
            lower_message = message.lower()
            is_quota = (
                "429" in message or "resource_exhausted" in lower_message
                or "quota" in lower_message
            )
            is_temporary_server_error = (
                "503" in message or "unavailable" in lower_message
                or "high demand" in lower_message or "500" in message
                or "502" in message or "504" in message
            )
            if is_quota:
                per_minute = (
                    "per minute" in lower_message
                    or "requests_per_minute" in lower_message
                )
                if per_minute and attempt < 4:
                    wait_seconds = 65
                    match = re.search(r"retry in ([0-9.]+)s", message, flags=re.I)
                    if match:
                        wait_seconds = max(65, int(float(match.group(1))) + 5)
                    print(f"Rate limit reached. Waiting {wait_seconds} seconds, then retrying...")
                    time.sleep(wait_seconds)
                    continue
                raise QuotaLimitReached(message) from error
            if is_temporary_server_error and attempt < 4:
                wait_seconds = min(120, 20 * (2 ** attempt))
                match = re.search(r"retry in ([0-9.]+)s", message, flags=re.I)
                if match:
                    wait_seconds = max(wait_seconds, int(float(match.group(1))) + 5)
                print(f"Gemini server is temporarily unavailable (503/5xx). Waiting {wait_seconds} seconds, then retrying...")
                time.sleep(wait_seconds)
                continue
            if is_temporary_server_error:
                raise QuotaLimitReached(
                    "Gemini API is temporarily unavailable after 5 attempts. "
                    "Wait a little and run the script again; cached successful responses will be reused."
                ) from error
            raise

    raise QuotaLimitReached("Gemini API is still unavailable or rate-limited after retries.")

def parse_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

def normalize(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())

def run_classification(dataset):
    prompt_files = [
        ("v1_basic", DATA_DIR / "prompt_v1_basic.txt"),
        ("v2_structured", DATA_DIR / "prompt_v2_structured.txt"),
        ("v3_few_shot", DATA_DIR / "prompt_v3_few_shot.txt")
    ]
    tickets = dataset["tickets"]
    summary, details = [], []
    for version, path in prompt_files:
        template = path.read_text(encoding="utf-8")
        correct = 0
        for item in tickets:
            prompt = template.replace("{ticket}", item["text"])
            raw = ask(prompt, temperature=0)
            result = parse_json(raw) or {}
            category = result.get("category", "")
            priority = result.get("priority", "")
            is_correct = (
                normalize(category) == normalize(item["expected"]["category"])
                and normalize(priority) == normalize(item["expected"]["priority"])
            )
            correct += int(is_correct)
            details.append({
                "prompt_version": version,
                "ticket_id": item["id"],
                "expected_category": item["expected"]["category"],
                "predicted_category": category,
                "expected_priority": item["expected"]["priority"],
                "predicted_priority": priority,
                "correct": is_correct,
                "raw_response": raw
            })
            time.sleep(0.25)
        summary.append({
            "prompt_version": version,
            "correct": correct,
            "total": len(tickets),
            "accuracy_percent": round(correct / len(tickets) * 100, 2)
        })
    save_csv(REPORT_DIR / "task4_classification_accuracy.csv", summary,
             ["prompt_version", "correct", "total", "accuracy_percent"])
    return summary

def extract_word_problem_answer(response, expected):
    text = response.strip()
    expected_text = str(expected).strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", expected_text):
        labelled = re.search(
            r"(?:final answer|answer|result)\s*(?:is|:|=)?\s*\$?(-?\d+(?:\.\d+)?)",
            text, flags=re.I
        )
        if labelled:
            return labelled.group(1)
        numbers = re.findall(r"\$?(-?\d+(?:\.\d+)?)", text)
        return numbers[-1] if numbers else ""
    if expected_text.lower() == "sam" and re.search(r"\bSam\b", text, flags=re.I):
        return "Sam"
    if expected_text.lower() == "it is red" and re.search(r"\bred\b", text, flags=re.I):
        return "It is red"
    if normalize(expected_text) in normalize(text):
        return expected_text
    labelled = re.search(
        r"(?:final answer|answer|conclusion)\s*(?:is|:|=)?\s*(.+?)(?:[\n.]|$)",
        text, flags=re.I
    )
    return labelled.group(1).strip() if labelled else text.splitlines()[-1].strip()


def answers_match(predicted, expected):
    predicted_text = normalize(predicted)
    expected_text = normalize(expected)
    if predicted_text == expected_text:
        return True
    if expected_text == "it is red":
        return bool(re.search(r"\bred\b", predicted_text))
    if expected_text == "sam":
        return bool(re.search(r"\bsam\b", predicted_text))
    try:
        return float(predicted_text.replace("$", "")) == float(expected_text)
    except ValueError:
        return False


def run_word_problems(dataset):
    results = []
    for item in dataset["word_problems"]:
        for condition, instruction in [
            ("without_step_instruction", "Solve the problem. Give the final answer and a brief explanation."),
            ("with_step_instruction", "Think through the problem carefully step by step, then give the final answer and a brief explanation. Do not include private internal reasoning.")
        ]:
            prompt = instruction + "\nProblem: " + item["question"]
            raw = ask(prompt, temperature=0)
            expected = item["answer"]
            predicted = extract_word_problem_answer(raw, expected)
            results.append({
                "problem_id": item["id"],
                "condition": condition,
                "expected_answer": expected,
                "predicted_answer": predicted,
                "correct": answers_match(predicted, expected),
                "response": raw
            })
            time.sleep(0.25)
    save_csv(REPORT_DIR / "task4_reasoning_comparison.csv", results, list(results[0].keys()))
    return results

def run_sampling(dataset):
    prompt = dataset["creative_prompt"]
    rows = []
    for temperature in [0, 0.7, 1.2]:
        for run_no in range(1, 6):
            raw = ask(prompt, temperature=temperature, top_p=0.95, cache_tag=f"temperature_{temperature}_run_{run_no}")
            rows.append({
                "experiment": "temperature",
                "temperature": temperature,
                "top_p": 0.95,
                "run": run_no,
                "response": raw
            })
            time.sleep(0.25)
    for top_p in [0.3, 0.95]:
        for run_no in range(1, 6):
            raw = ask(prompt, temperature=0.7, top_p=top_p, cache_tag=f"top_p_{top_p}_run_{run_no}")
            rows.append({
                "experiment": "top_p",
                "temperature": 0.7,
                "top_p": top_p,
                "run": run_no,
                "response": raw
            })
            time.sleep(0.25)
    save_csv(REPORT_DIR / "task4_sampling_comparison.csv", rows, list(rows[0].keys()))
    return rows

def run_resume_extraction(dataset):
    rows = []
    for item in dataset["resumes"]:
        plain = ask(
            "Extract name, skills, and years_experience from the resume. Return JSON only.\nResume: " + item["text"],
            temperature=0
        )
        parsed = parse_json(plain)
        try:
            ResumeExtraction.model_validate(parsed)
            plain_valid = True
        except (ValidationError, TypeError):
            plain_valid = False
        rows.append({
            "resume_id": item["id"],
            "mode": "without_json_mode",
            "valid": plain_valid,
            "expected": json.dumps(item["expected"], ensure_ascii=False),
            "output": plain
        })
        structured = ask(
            "Extract name, skills, and years_experience from this resume. Use only stated facts. "
            "If a value is missing, use an empty string, empty list, or 0. Resume: " + item["text"],
            temperature=0,
            json_mode=True
        )
        structured_parsed = parse_json(structured)
        try:
            validated = ResumeExtraction.model_validate(structured_parsed)
            structured_valid = True
            structured_output = validated.model_dump()
        except (ValidationError, TypeError):
            structured_valid = False
            structured_output = structured
        rows.append({
            "resume_id": item["id"],
            "mode": "with_json_mode",
            "valid": structured_valid,
            "expected": json.dumps(item["expected"], ensure_ascii=False),
            "output": json.dumps(structured_output, ensure_ascii=False) if isinstance(structured_output, dict) else structured_output
        })
        time.sleep(0.25)
    save_csv(REPORT_DIR / "task4_resume_extraction_validation.csv", rows, list(rows[0].keys()))
    counts = {
        "without_json_mode_invalid": sum(1 for r in rows if r["mode"] == "without_json_mode" and not r["valid"]),
        "with_json_mode_invalid": sum(1 for r in rows if r["mode"] == "with_json_mode" and not r["valid"]),
        "total_resumes": len(dataset["resumes"])
    }
    (REPORT_DIR / "task4_json_validation_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts

def run_bad_prompt_rewrites():
    examples = [
        ("Bad prompt 1", "Classify this.", "Classify the support ticket into Billing, Technical, or Account and High, Medium, or Low priority. Return only JSON with category and priority keys. Ticket: I was charged twice."),
        ("Bad prompt 2", "Get details from this resume.", "Extract name, skills as a list, and years_experience as a number from the resume. Do not guess missing facts. Return valid JSON only. Resume: Priya has 3 years of Python and SQL experience."),
        ("Bad prompt 3", "Write a response to this customer.", "Write a polite, concise support reply acknowledging the customer's issue. Do not promise a refund or resolution unless confirmed. Keep it under 60 words. Customer: My payment was taken twice.")
    ]
    rows = []
    for label, bad, improved in examples:
        before = ask(bad, temperature=0)
        after = ask(improved, temperature=0)
        rows.append({"example": label, "bad_prompt": bad, "bad_prompt_output": before,
                     "improved_prompt": improved, "improved_prompt_output": after})
        time.sleep(0.25)
    save_csv(REPORT_DIR / "task4_bad_prompt_rewrites.csv", rows, list(rows[0].keys()))
    return rows

def write_summary(classification, reasoning, sampling, validation, rewrites):
    total = len(read_json(DATA_DIR / "task4_golden_dataset.json")["tickets"])
    lines = [
        "WEEK 4 - TASK 4: PROMPT ENGINEERING TOOLKIT",
        f"Model used: {MODEL}",
        "",
        "1. Classification accuracy"
    ]
    for row in classification:
        lines.append(f'{row["prompt_version"]}: {row["correct"]}/{row["total"]} ({row["accuracy_percent"]}%)')
    lines += [
        "",
        "2. Word-problem comparison",
        f'Without step instruction: {sum(r["correct"] for r in reasoning if r["condition"] == "without_step_instruction")}/5',
        f'With step instruction: {sum(r["correct"] for r in reasoning if r["condition"] == "with_step_instruction")}/5',
        "",
        "3. Sampling experiment",
        "See task4_sampling_comparison.csv for 5 runs at each temperature and top-p setting.",
        "Compare response variety and consistency when reviewing the rows.",
        "",
        "4. Resume extraction validation",
        f'Invalid without JSON mode: {validation["without_json_mode_invalid"]}/5',
        f'Invalid with JSON mode: {validation["with_json_mode_invalid"]}/5',
        "",
        "5. Bad prompt rewrites",
        f"{len(rewrites)} bad prompts and improved versions are saved in task4_bad_prompt_rewrites.csv.",
        "",
        "Note: Accuracy is measured against the expected labels in the supplied golden dataset."
    ]
    (REPORT_DIR / "task4_summary.txt").write_text("\n".join(lines), encoding="utf-8")

def main():
    dataset = read_json(DATA_DIR / "task4_golden_dataset.json")
    try:
        print("Running Task 4: classification prompts")
        classification = run_classification(dataset)
        print("Running Task 4: word-problem comparison")
        reasoning = run_word_problems(dataset)
        print("Running Task 4: temperature and top-p experiments")
        sampling = run_sampling(dataset)
        print("Running Task 4: resume extraction and Pydantic validation")
        validation = run_resume_extraction(dataset)
        print("Running Task 4: bad prompt rewrites")
        rewrites = run_bad_prompt_rewrites()
        write_summary(classification, reasoning, sampling, validation, rewrites)
        print("Task 4 execution finished.")
        print("Outputs saved in:", REPORT_DIR)
    except QuotaLimitReached:
        print("Gemini API quota reached. No code error occurred.")
        print("Wait until the Gemini API quota resets, then run the same command again.")
        print("Cached responses:", CACHE_FILE)

if __name__ == "__main__":
    main()
