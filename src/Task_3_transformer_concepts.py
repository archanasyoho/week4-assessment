import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "task3_sample_inputs.json"
REPORT_DIR = ROOT / "reports" / "Task_3"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def softmax(values):
    values = values - np.max(values, axis=-1, keepdims=True)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values, axis=-1, keepdims=True)

def single_head_attention(x):
    d_model = x.shape[1]
    q = x.copy()
    k = x.copy()
    v = x.copy()
    scores = q @ k.T / np.sqrt(d_model)
    weights = softmax(scores)
    output = weights @ v
    return q, k, v, scores, weights, output

def multi_head_attention(x):
    d_model = x.shape[1]
    head_dim = d_model // 2
    outputs = []
    head_weights = []
    for head in range(2):
        start = head * head_dim
        end = start + head_dim
        q = x[:, start:end]
        k = x[:, start:end]
        v = x[:, start:end]
        scores = q @ k.T / np.sqrt(head_dim)
        weights = softmax(scores)
        outputs.append(weights @ v)
        head_weights.append(weights)
    concatenated = np.concatenate(outputs, axis=1)
    projection = np.array([
        [1.0, 0.0, 0.1, 0.0],
        [0.0, 1.0, 0.0, 0.1],
        [0.1, 0.0, 1.0, 0.0],
        [0.0, 0.1, 0.0, 1.0]
    ])
    projected_output = concatenated @ projection
    return head_weights, concatenated, projected_output

def positional_encoding(position_count=10, dimensions=8):
    positions = np.arange(position_count)[:, np.newaxis]
    dimensions_array = np.arange(dimensions)[np.newaxis, :]
    angle_rates = 1 / np.power(
        10000, (2 * (dimensions_array // 2)) / dimensions
    )
    angles = positions * angle_rates
    encoding = np.zeros((position_count, dimensions))
    encoding[:, 0::2] = np.sin(angles[:, 0::2])
    encoding[:, 1::2] = np.cos(angles[:, 1::2])
    return encoding

def save_matrix(path, matrix):
    np.savetxt(path, matrix, delimiter=",", fmt="%.6f")

def run_attention(data):
    x = np.array(data["embedding_matrix"], dtype=float)
    q, k, v, scores, weights, output = single_head_attention(x)
    row_sums = weights.sum(axis=1)
    save_matrix(REPORT_DIR / "task3_single_head_attention_weights.csv", weights)
    save_matrix(REPORT_DIR / "task3_single_head_output.csv", output)
    save_matrix(REPORT_DIR / "task3_attention_scores.csv", scores)

    head_weights, concatenated, projected = multi_head_attention(x)
    save_matrix(REPORT_DIR / "task3_multi_head_1_weights.csv", head_weights[0])
    save_matrix(REPORT_DIR / "task3_multi_head_2_weights.csv", head_weights[1])
    save_matrix(REPORT_DIR / "task3_multi_head_concatenated.csv", concatenated)
    save_matrix(REPORT_DIR / "task3_multi_head_projected_output.csv", projected)

    with (REPORT_DIR / "task3_attention_results.txt").open("w", encoding="utf-8") as file:
        file.write("SINGLE-HEAD SELF-ATTENTION\n")
        file.write("Q = K = V = input embedding matrix (demonstration setup)\n")
        file.write("Scores = Q @ K.T / sqrt(d_model)\n")
        file.write("4x4 attention weights:\n")
        file.write(np.array2string(weights, precision=4, suppress_small=True))
        file.write("\nRow sums:\n")
        file.write(np.array2string(row_sums, precision=6))
        file.write("\nAll rows sum to 1.0: " + str(np.allclose(row_sums, 1.0)))
        file.write("\n\nSingle-head output:\n")
        file.write(np.array2string(output, precision=4, suppress_small=True))
        file.write("\n\nTWO-HEAD SELF-ATTENTION\n")
        file.write("Two heads use 2 dimensions each. Their outputs are concatenated,\n")
        file.write("then multiplied by an output projection matrix.\n")
        file.write("\nHead 1 weights:\n")
        file.write(np.array2string(head_weights[0], precision=4))
        file.write("\nHead 2 weights:\n")
        file.write(np.array2string(head_weights[1], precision=4))
        file.write("\nConcatenated output:\n")
        file.write(np.array2string(concatenated, precision=4))
        file.write("\nProjected output:\n")
        file.write(np.array2string(projected, precision=4))
    print("Single-head attention row sums:", row_sums)
    print("All attention rows sum to 1.0:", np.allclose(row_sums, 1.0))

def run_positional_encoding():
    encoding = positional_encoding(10, 8)
    save_matrix(REPORT_DIR / "task3_positional_encoding.csv", encoding)
    plt.figure(figsize=(9, 5))
    plt.imshow(encoding, aspect="auto")
    plt.xlabel("Embedding dimension")
    plt.ylabel("Position")
    plt.title("Sinusoidal Positional Encoding (10 positions, 8 dimensions)")
    plt.colorbar(label="Encoding value")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "task3_positional_encoding.png", dpi=150)
    plt.close()
    print("Positional encoding shape:", encoding.shape)

def run_huggingface_examples(data):
    output_file = REPORT_DIR / "task3_huggingface_examples.txt"
    try:
        from transformers import pipeline
        fill_mask = pipeline("fill-mask", model="google-bert/bert-base-uncased")
        text_generation = pipeline("text-generation", model="openai-community/gpt2")
        bert_result = fill_mask(data["bert_text"])
        gpt_result = text_generation(
            data["gpt2_prompt"],
            max_new_tokens=30,
            num_return_sequences=1,
            do_sample=False,
            pad_token_id=50256
        )
        with output_file.open("w", encoding="utf-8") as file:
            file.write("BERT FILL-MASK EXAMPLE\n")
            file.write("Input: " + data["bert_text"] + "\n")
            file.write("Top predictions:\n")
            for item in bert_result[:5]:
                file.write(
                    f"{item['token_str'].strip()}: {item['score']:.4f}\n"
                )
            file.write("\nGPT-2 TEXT-GENERATION EXAMPLE\n")
            file.write("Prompt: " + data["gpt2_prompt"] + "\n")
            file.write("Generated text:\n")
            file.write(gpt_result[0]["generated_text"] + "\n")
        print("Hugging Face examples saved.")
    except Exception as error:
        output_file.write_text(
            "Hugging Face model execution could not be completed.\n"
            f"Error: {type(error).__name__}: {error}\n"
            "Check internet access and install requirements, then run again.\n",
            encoding="utf-8"
        )
        print("Hugging Face example error:", error)

def save_explanation():
    explanation = (
        "ENCODER-ONLY VS DECODER-ONLY AND WHY TRANSFORMERS REPLACED RNNs\n"
        "1. Encoder-only models such as BERT read the full input context and are useful for "
        "classification, search and masked-word prediction.\n"
        "2. Decoder-only models such as GPT predict the next token using previously generated "
        "tokens and are useful for text generation.\n"
        "3. Encoder models use bidirectional attention, while decoder models use causal "
        "attention to prevent access to future tokens.\n"
        "4. Transformers use attention to connect tokens directly, helping them model "
        "long-range relationships.\n"
        "5. Unlike sequential RNN processing, transformer operations can be parallelised "
        "across tokens during training.\n"
        "6. Transformers also support efficient scaling and multi-head attention, although "
        "they can require substantial memory and compute.\n"
    )
    (REPORT_DIR / "task3_encoder_decoder_explanation.txt").write_text(
        explanation, encoding="utf-8"
    )

def main():
    with DATA_FILE.open(encoding="utf-8") as file:
        data = json.load(file)
    run_attention(data)
    run_positional_encoding()
    run_huggingface_examples(data)
    save_explanation()
    print("\nTask 3 execution finished.")
    print("Outputs saved in:", REPORT_DIR)

if __name__ == "__main__":
    main()
