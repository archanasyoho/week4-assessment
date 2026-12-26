import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "Task_1"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

models = [
    ["GPT", "OpenAI", "Closed / proprietary", "GPT-6.2 Sol", "1,050,000 tokens",
     "Reasoning, coding, text/image input, function calling and structured outputs",
     "https://developers.openai.com/api/docs/models/gpt-6.2-sol"],
    ["Claude", "Anthropic", "Closed / proprietary", "Claude Sonnet 5.5", "1,000,000 tokens",
     "Coding, knowledge work, long-context processing and adaptive reasoning",
     "https://platform.claude.com/docs/en/models/sonnet-5-5/overview"],
    ["Llama", "Meta", "Open weights (Meta license applies)", "Llama 4 Scout",
     "Up to 10,000,000 tokens",
     "Custom deployment, customization, multimodal understanding and long-context use",
     "https://ai.meta.com/blog/llama-4-multimodal-intelligence/"],
    ["Gemini", "Google DeepMind", "Closed / proprietary", "Gemini 4 Hydrogen",
     "Up to 1,000,000 combined input/output tokens",
     "Multimodal text, image, audio and video input; fast execution and agentic workflows",
     "https://deepmind.google/models/model-cards/gemini-4-hydrogen/"]
]

comparison_path = REPORT_DIR / "task1_model_comparison.csv"
with comparison_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["Model Family", "Owner", "Weights", "Example Model",
                     "Context Window", "Strengths", "Official Source"])
    writer.writerows(models)

recommendations = """WEEK 4 - TASK 1: MODEL RECOMMENDATIONS

PUBLIC CUSTOMER-SUPPORT BOT - GPT-6.2 Sol
1. GPT-6.2 Sol is available through a hosted API.
2. It supports function calling to connect approved support tools.
3. Structured outputs help return consistent response formats.
4. Its reasoning and text-generation capabilities can answer questions and summarize issues.
5. Use approved company knowledge and human escalation for sensitive or unresolved cases.

PRIVATE ON-PREMISE DOCUMENT TOOL - Llama 4 Scout
1. Llama 4 Scout provides downloadable open weights, subject to Meta's license.
2. The organization can deploy it on infrastructure it controls.
3. This can provide more control over private document processing and storage.
4. Its long-context capability can help with large document collections, depending on deployment.
5. Check license terms, hardware, access controls, security and performance before deployment.

NOTES
Open weights do not mean unrestricted open-source use. Review the license.
Context limits can vary by model version and hosting provider.
Recommendations are based on the stated use cases, not a universal model ranking.

COST PRICING CHECK
The prices configured in the token and cost script are assumptions and should be verified
against the selected provider's current official pricing before being presented as live rates.
For 1,000 chats/day, 1,500 input tokens and 400 output tokens per chat:
Daily estimated cost = (1.5 x $2) + (0.4 x $10) = $7.00
30-day estimated cost = $210.00
"""
recommendation_path = REPORT_DIR / "task1_model_recommendations.txt"
recommendation_path.write_text(recommendations, encoding="utf-8")

print("Task 1 model comparison outputs created.")
print(f"Comparison table: {comparison_path}")
print(f"Recommendations: {recommendation_path}")
