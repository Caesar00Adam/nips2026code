import ast
import base64
import gc
import io
import json
import os
import re
import time
from multiprocessing import Pool
from typing import Dict, Iterator, List, Tuple

import pandas as pd
from datasets import load_dataset
from openai import OpenAI
from pdf2image import convert_from_path
from PIL import Image, ImageDraw
from tqdm import tqdm


model = ""
api_key = ""
base_url = ""
base_url_eval = ""

JUDGE_MODELS = [
    "gpt-4o",
    "gemini-2.5-flash",
    "qwen3-max",
]

INPUT_PARQUET_FILE = "cn.parquet"
OUTPUT_EXCEL_FILE = f'outputs/eval_bbox_{model.replace("/", "_")}.xlsx'
NUM_PROCESSES = 32
PDF_BASE_DIRECTORY = "data/pdfs/cn" 
BBOX_TXT_PATH = "data/bbox.txt"

QUESTION_TYPE_CLASSES = [
    "single_choice",
    "multiple_choice",
    "numerical_precise",
    "numerical_approximate",
    "open_ended",
]
REASONING_TYPE_CLASSES = [
    "Quantitative Calculation",
    "Pattern Identification",
    "Comparative Analysis",
    "Logical Deduction",
    "Comprehensive Synthesis",
]
DOMAIN_CLASSES = [
    "Financial Statement Analysis",
    "Valuation",
    "M&A and Capital Structure",
    "Industry & Competitive Analysis",
    "Business Segments",
    "Portfolio Management",
    "Fund Performance & Attribution",
    "Risk Management",
    "Macroeconomic Indicators",
    "Macro Markets",
    "ESG & Sustainability",
    "Fintech & Innovation",
]
SIZE_CLASSES = ["S", "M", "L"]


def process_str(s: str) -> str:
    """Extract the outermost JSON list from a model response."""
    start_index = s.find("[")
    end_index = s.rfind("]")
    if start_index == -1 or end_index == -1 or start_index >= end_index:
        return ""
    return s[start_index : end_index + 1]


def get_pdf_path(pdf_name: str) -> str:
    pdf_name_str = str(pdf_name)
    if not pdf_name_str.upper().endswith(".PDF"):
        pdf_name_str += ".PDF"
    return os.path.join(PDF_BASE_DIRECTORY, pdf_name_str)


def encode_image_from_pil(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    buffered.close()
    return encoded


def get_pdf_page_images(pdf_path: str) -> List[Image.Image]:
    """Convert a PDF to page images and overlay red bounding boxes when available."""
    if not os.path.exists(pdf_path):
        print(f"   [Path Error] File not found: {pdf_path}")
        return []

    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    target_bboxes = {}
    found_bbox = False

    if os.path.exists(BBOX_TXT_PATH):
        try:
            with open(BBOX_TXT_PATH, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 3 and parts[1].strip() == pdf_name:
                        dict_str = parts[2].strip().strip('"').strip("'")
                        try:
                            try:
                                target_bboxes = json.loads(dict_str)
                            except json.JSONDecodeError:
                                target_bboxes = ast.literal_eval(dict_str)
                            found_bbox = True
                        except Exception as error:
                            print(f"   [Parse Error] Failed to parse bbox for {pdf_name}: {error}")
                        break
        except Exception as error:
            print(f"   [File Error] Failed to read bbox file: {error}")

    if not found_bbox:
        print(f"   [Info] No bbox data found for {pdf_name}; using original pages.")

    target_dpi = 110
    try:
        images = convert_from_path(pdf_path, dpi=target_dpi)
    except Exception as error:
        print(f"   [Conversion Error] Failed to convert PDF to images: {error}")
        return []

    if not found_bbox:
        return images

    scale_factor = target_dpi / 72.0
    for index, image in enumerate(images):
        page_num_str = str(index + 1)
        if page_num_str not in target_bboxes:
            continue

        image_rgba = image.convert("RGBA")
        overlay = Image.new("RGBA", image_rgba.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)
        img_w, img_h = image_rgba.size
        margin = 5

        for bbox in target_bboxes[page_num_str]:
            if len(bbox) != 4:
                continue
            raw_x0, raw_y0, raw_x1, raw_y1 = [coord * scale_factor for coord in bbox]
            x0 = max(margin, min(img_w - margin, raw_x0))
            y0 = max(margin, min(img_h - margin, raw_y0))
            x1 = max(margin, min(img_w - margin, raw_x1))
            y1 = max(margin, min(img_h - margin, raw_y1))
            if x1 > x0 and y1 > y0:
                draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0, 160), width=5)

        images[index] = Image.alpha_composite(image_rgba, overlay).convert("RGB")

    return images


def format_pdf_prompt(group_df: pd.DataFrame) -> str:
    prompt_final = '''You are a professional financial domain expert. I have uploaded a complete financial report PDF as page screenshots with red-box chart annotations, along with a series of financial questions. Each question is related only to the chart content highlighted by the red boxes. Please answer the questions based on the chart content inside the marked regions.

The question types are: single_choice, multiple_choice, numerical_precise, numerical_approximate, and open_ended.
- For single_choice, the answer is a single option letter.
- For multiple_choice, the answer is multiple option letters.
- For numerical_precise and numerical_approximate, the answer is a pure number without any units.
- For open_ended, the answer is a string of text.

Your task is to determine the correct answer for each question.
I will provide all questions at once. Please answer them in order. The response MUST be in JSON format.

Output Requirements:
1. Output ONLY the JSON answers. Do not include reasoning or any other text.
2. For each question, output a dictionary with key "answer" and a string value.
   - Example for single_choice: {"answer": "C"}
   - Example for multiple_choice: {"answer": "ABD"}
   - Example for numerical_precise/numerical_approximate: {"answer": "12.3"}
   - Example for open_ended: {"answer": "This is a text answer"}
3. The outermost structure must be a list of question-result dictionaries in the same order as the questions.
4. The outermost structure must always be a list, even if there is only one question.
**Top Priority**: Ensure the number of answers matches the number of questions, preserve one-to-one alignment, and strictly follow the required output format.

A strict format reference is shown below. Only follow the format, not the content:
[
{
"answer": "C"
},
{
"answer": "ABD"
},
{
"answer": "12.3"
},
{
"answer": "This is a text answer"
}
]

Here is the set of financial questions to answer:
'''
    question_count = 0
    for _, item in group_df.iterrows():
        question_count += 1
        q_type = QUESTION_TYPE_CLASSES[item["question_type"]]
        q_text = item["question"]
        options = item["option"]
        prompt_final += f"Question {question_count} (Type: {q_type}): {q_text}\n\n"
        if q_type in ["single_choice", "multiple_choice"] and options:
            prompt_final += f"Options: {options}\n\n"
    return prompt_final


def get_model_response_pdf(client: OpenAI, prompt: str, page_images: List[Image.Image]) -> str:
    try:
        content = []
        if not page_images:
            print("     Empty or unreadable PDF; skipping API request.")
            return ""

        for page_img in page_images:
            base64_image = encode_image_from_pil(page_img)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                }
            )
            page_img.close()

        content.append({"type": "text", "text": prompt})
        print(f"Current PDF page count: {len(page_images)}")

        repeat_time = 0
        while True:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                temperature=0,
                seed=1234,
            )
            print(response)
            if response.id is None:
                print("Response ID is None; retrying.")
                time.sleep(1)
                repeat_time += 1
                if repeat_time > 2:
                    return ""
                continue

            response_text = response.choices[0].message.content or ""
            address_str = process_str(response_text)
            if not address_str:
                repeat_time += 1
                if repeat_time > 0:
                    print("Incorrect output, attempt", repeat_time)
                    return ""
                continue
            return address_str
    except Exception as error:
        print(f"Error: {error}")
        return ""
    finally:
        gc.collect()


def _extract_judge_score(response_text: str) -> int:
    match = re.search(r"\b[0-5]\b", response_text.strip())
    if match:
        return int(match.group(0))
    fallback = re.search(r"[0-5]", response_text)
    return int(fallback.group(0)) if fallback else -1


def score_open_ended(client: OpenAI, question: str, context: str, model_answer: str) -> Tuple[float, bool]:
    judge_prompt = """You are a professional financial domain expert. I will provide an open-ended financial question, its reference answer, and an answer to be evaluated. Please score the evaluated answer based on the question and the reference answer.
Scoring must be an integer between 0 and 5, where 0 is the lowest and 5 is the highest. The reference answer is provided only for guidance and does not necessarily represent a perfect answer.
Output requirement: return only one integer from 0 to 5, with no punctuation and no extra text.
"""
    final_prompt = (
        judge_prompt
        + f"The question is: {question}\n\n"
        + f"The reference answer is: {context}\n\n"
        + f"The answer to evaluate is: {model_answer}\n\n"
    )

    scores = []
    for judge_model in JUDGE_MODELS:
        try:
            response = client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": final_prompt}],
                max_tokens=16,
                temperature=0,
                seed=1234,
            )
            response_text = response.choices[0].message.content or ""
            score = _extract_judge_score(response_text)
            print(f"Judge model {judge_model} output: {response_text}")
            if 0 <= score <= 5:
                scores.append(score)
        except Exception as error:
            print(f"   [LLM Judge Error: {error}]")

    if not scores:
        return -1, False
    return sum(scores) / len(scores), False


def check_single(item: Dict, model_answer_str: str, client: OpenAI) -> Tuple[bool, float]:
    question_type = QUESTION_TYPE_CLASSES[item["question_type"]]
    correct_answer = str(item["answer"]) if item["answer"] is not None else ""
    pred_answer = str(model_answer_str).strip()

    if question_type in ["single_choice", "multiple_choice"]:
        model_answers = {char for char in pred_answer.upper() if char in "ABCDEFGHIJK"}
        correct_answers = {char for char in correct_answer.upper() if char in "ABCDEFGHIJK"}
        return model_answers == correct_answers, -1

    if question_type.startswith("numerical_"):
        try:
            clean_pred = re.sub(r"[^\d.-]", "", pred_answer)
            if clean_pred.count(".") > 1:
                clean_pred = clean_pred.replace(".", "", clean_pred.count(".") - 1)
            if clean_pred.count("-") > 1:
                clean_pred = clean_pred.replace("-", "", clean_pred.count("-") - 1)
            if clean_pred in {"", ".", "-"}:
                raise ValueError("Invalid numeric string")

            clean_correct = re.sub(r"[^\d.-]", "", correct_answer)
            model_value = float(clean_pred)
            correct_value = float(clean_correct)
        except (ValueError, TypeError) as error:
            print(
                f"  [Numeric Conversion Error] Failed to convert '{pred_answer}' "
                f"(cleaned: '{clean_pred}') or '{correct_answer}' to float. Error: {error}"
            )
            return False, -1

        if question_type == "numerical_precise":
            return abs(model_value) == abs(correct_value), -1
        if correct_value == 0:
            return model_value == 0, -1
        return abs(model_value - correct_value) / abs(correct_value) <= 0.05, -1

    if question_type == "open_ended":
        score, _ = score_open_ended(client, item["question"], correct_answer, pred_answer)
        return False, score

    return False, -1


def check_answers(questions_df: pd.DataFrame, parsed_answers_json: List[Dict], client: OpenAI) -> List[Dict]:
    all_results = []
    num_questions = len(questions_df)
    all_items = list(questions_df.iterrows())
    num_answers_from_model = len(parsed_answers_json)

    for index in range(num_questions):
        _, item = all_items[index]
        model_answer_str = ""

        if index < num_answers_from_model:
            try:
                model_answer_str = parsed_answers_json[index].get("answer", "")
            except Exception:
                model_answer_str = ""
        else:
            print(
                f"   [Warning] The model returned {num_answers_from_model} answers, "
                f"but {num_questions} questions were provided."
            )

        is_correct, llm_score = check_single(item.to_dict(), model_answer_str, client)
        all_results.append(
            {
                "Q_id": item["Q_id"],
                "PDF": item["PDF"],
                "question_type": item["question_type"],
                "question": item["question"],
                "option": item["option"],
                "answer": item["answer"],
                "domain": item["domain"],
                "size": item["size"],
                "reasoning_type": item["reasoning_type"],
                "pred_answer": model_answer_str,
                "correct_or_not": is_correct,
                "llm_score": llm_score,
            }
        )

    return all_results


def make_client(key: str, url: str) -> OpenAI:
    return OpenAI(api_key=key, base_url=url or None)


def process_pdf(args: Tuple[str, pd.DataFrame, str, str]) -> List[Dict]:
    pdf_name, questions_df, key, url = args
    client = make_client(key, url)
    eval_client = make_client(key, base_url_eval)

    model_api_response = ""
    parsed_answers_json = []

    try:
        pdf_path = get_pdf_path(pdf_name)
        page_images = get_pdf_page_images(pdf_path)
        pdf_prompt = format_pdf_prompt(questions_df)
        model_api_response = get_model_response_pdf(client, pdf_prompt, page_images).replace("\n", "")

        if model_api_response:
            try:
                parsed_answers_json = json.loads(model_api_response)
                if not isinstance(parsed_answers_json, list):
                    print("   [Warning] Parsed JSON answer is not a list.")
                    parsed_answers_json = []
            except json.JSONDecodeError as error:
                print(f"   [Critical Error] JSON parsing failed: {error}")
                print(f"   Failed API response: {model_api_response}")
                parsed_answers_json = []
        else:
            print("   [Critical Error] API returned no valid response.")
    except Exception as error:
        print(f"   [Critical Error] Unexpected error while processing PDF {pdf_name}: {error}")

    all_results_for_this_pdf = check_answers(questions_df, parsed_answers_json, eval_client)
    for result in all_results_for_this_pdf:
        result["model_api_response"] = model_api_response

    gc.collect()
    return all_results_for_this_pdf


def calculate_scores(df: pd.DataFrame):
    print("\n" + "=" * 50)
    print(" Evaluation Report")
    print("=" * 50)

    df["llm_score"] = pd.to_numeric(df["llm_score"], errors="coerce").fillna(-1)
    total_pdfs = df["PDF"].nunique()
    total_questions = len(df)
    print("\n--- Overall Statistics ---")
    print(f"Total tested PDFs: {total_pdfs}")
    print(f"Total tested questions: {total_questions}")

    sc_df = df[df["question_type"] == "single_choice"]
    sc_total = len(sc_df)
    print("\n--- Single Choice (single_choice) ---")
    if sc_total > 0:
        sc_correct = len(sc_df[sc_df["correct_or_not"] == True])
        print(f"   - Total: {sc_total}")
        print(f"   - Correct: {sc_correct} ({(sc_correct / sc_total):.2%})")
        print(f"   - Incorrect: {sc_total - sc_correct} ({((sc_total - sc_correct) / sc_total):.2%})")
    else:
        print("   - No questions of this type")

    mc_df = df[df["question_type"] == "multiple_choice"]
    mc_total = len(mc_df)
    print("\n--- Multiple Choice (multiple_choice) ---")
    if mc_total > 0:
        mc_correct = len(mc_df[mc_df["correct_or_not"] == True])
        print(f"   - Total: {mc_total}")
        print(f"   - Correct: {mc_correct} ({(mc_correct / mc_total):.2%})")
        print(f"   - Incorrect: {mc_total - mc_correct} ({((mc_total - mc_correct) / mc_total):.2%})")
    else:
        print("   - No questions of this type")

    np_df = df[df["question_type"] == "numerical_precise"]
    np_total = len(np_df)
    print("\n--- Numerical Precise (numerical_precise) ---")
    if np_total > 0:
        np_correct = len(np_df[np_df["correct_or_not"] == True])
        print(f"   - Total: {np_total}")
        print(f"   - Correct: {np_correct} ({(np_correct / np_total):.2%})")
        print(f"   - Incorrect: {np_total - np_correct} ({((np_total - np_correct) / np_total):.2%})")
    else:
        print("   - No questions of this type")

    na_df = df[df["question_type"] == "numerical_approximate"]
    na_total = len(na_df)
    print("\n--- Numerical Approximate (numerical_approximate) ---")
    if na_total > 0:
        na_correct = len(na_df[na_df["correct_or_not"] == True])
        print(f"   - Total: {na_total}")
        print(f"   - Correct: {na_correct} ({(na_correct / na_total):.2%})")
        print(f"   - Incorrect: {na_total - na_correct} ({((na_total - na_correct) / na_total):.2%})")
    else:
        print("   - No questions of this type")

    oe_df = df[df["question_type"] == "open_ended"]
    oe_total = len(oe_df)
    print("\n--- Open Ended (open_ended) ---")
    print(f"   - Total: {oe_total}")
    if oe_total > 0:
        failed_count = len(oe_df[oe_df["llm_score"] < 0])
        valid_scores = oe_df[oe_df["llm_score"].between(0, 5)]["llm_score"]
        print(f"   - Failed scoring: {failed_count}")
        if not valid_scores.empty:
            print(f"   - Average score (0-5, excluding failures): {valid_scores.mean():.2f}")

    print("\n--- Objective Questions Total (single, multiple, numerical) ---")
    non_oe_df = df[df["question_type"] != "open_ended"]
    non_oe_total = len(non_oe_df)
    if non_oe_total > 0:
        non_oe_correct = len(non_oe_df[non_oe_df["correct_or_not"] == True])
        print(f"   - Total objective questions: {non_oe_total}")
        print(f"   - Correct: {non_oe_correct} ({(non_oe_correct / non_oe_total):.2%})")
        print(
            f"   - Incorrect: {non_oe_total - non_oe_correct} "
            f"({((non_oe_total - non_oe_correct) / non_oe_total):.2%})"
        )
    else:
        print("   - No objective questions")

    print("\n" + "=" * 50)


def job_generator(ds: "datasets.Dataset", test_limit: int, key: str, url: str) -> Iterator[Tuple]:
    current_pdf_name = None
    current_pdf_questions = []
    processed_pdf_count = 0

    def dispatch_tasks(pdf_name, questions, dispatch_key, dispatch_url):
        if len(questions) > 15:
            mid_index = len(questions) // 2
            part1 = questions[:mid_index]
            part2 = questions[mid_index:]
            yield (pdf_name, pd.DataFrame(part1), dispatch_key, dispatch_url)
            yield (pdf_name, pd.DataFrame(part2), dispatch_key, dispatch_url)
            print(
                f"   -> [Split] {pdf_name} contains {len(questions)} samples; "
                f"split into {len(part1)} and {len(part2)} groups."
            )
        else:
            yield (pdf_name, pd.DataFrame(questions), dispatch_key, dispatch_url)

    print("--- 2. Start streaming Parquet questions... ---")

    for item in ds:
        pdf_name = str(item["PDF"])
        if current_pdf_name is None:
            current_pdf_name = pdf_name

        if pdf_name != current_pdf_name:
            yield from dispatch_tasks(current_pdf_name, current_pdf_questions, key, url)
            processed_pdf_count += 1

            if test_limit is not None and processed_pdf_count >= test_limit:
                print(f"--- [Test Mode] Reached the limit of {test_limit} PDFs. Stopping. ---")
                return

            current_pdf_name = pdf_name
            current_pdf_questions = [item]
        else:
            current_pdf_questions.append(item)

    if current_pdf_questions and (test_limit is None or processed_pdf_count < test_limit):
        yield from dispatch_tasks(current_pdf_name, current_pdf_questions, key, url)


def main():
    start_time = time.time()

    print(f"\n--- 1. Streaming Parquet file: {INPUT_PARQUET_FILE} ---")
    dataset = load_dataset("parquet", data_files=INPUT_PARQUET_FILE, streaming=True)
    ds = dataset["train"]

    test_pdf_limit = None
    if test_pdf_limit is None:
        print("--- [Full Run] Processing all PDFs. Total count will be determined during scanning. ---")
    else:
        print(f"--- [Test Mode] Processing only the first {test_pdf_limit} PDFs. ---")

    jobs_iterable = job_generator(ds, test_pdf_limit, api_key, base_url)

    print(f"--- 3. Start evaluation with {NUM_PROCESSES} processes ---")
    all_results_list_of_lists = []
    with Pool(processes=NUM_PROCESSES) as pool:
        desc = f"Evaluating PDFs (total: {test_pdf_limit or 'unknown'})"
        results_iterator = pool.imap_unordered(process_pdf, jobs_iterable)
        for result_list in tqdm(results_iterator, total=test_pdf_limit, desc=desc):
            all_results_list_of_lists.append(result_list)

    all_results = [item for sublist in all_results_list_of_lists for item in sublist]
    if not all_results:
        print("\nNo results were processed.")
        return

    combined_df = pd.DataFrame(all_results)

    print("\n--- 5. Converting ClassLabel IDs to names... ---")
    combined_df["question_type"] = combined_df["question_type"].apply(
        lambda value: QUESTION_TYPE_CLASSES[value] if isinstance(value, int) and value >= 0 else str(value)
    )
    combined_df["reasoning_type"] = combined_df["reasoning_type"].apply(
        lambda value: REASONING_TYPE_CLASSES[value] if isinstance(value, int) and value >= 0 else str(value)
    )
    combined_df["domain"] = combined_df["domain"].apply(
        lambda value: DOMAIN_CLASSES[value] if isinstance(value, int) and value >= 0 else str(value)
    )
    combined_df["size"] = combined_df["size"].apply(
        lambda value: SIZE_CLASSES[value] if isinstance(value, int) and value >= 0 else str(value)
    )

    columns_order = [
        "Q_id",
        "PDF",
        "question_type",
        "domain",
        "size",
        "reasoning_type",
        "correct_or_not",
        "llm_score",
        "pred_answer",
        "answer",
        "question",
        "option",
        "model_api_response",
    ]
    existing_cols_ordered = [col for col in columns_order if col in combined_df.columns]
    other_cols = [col for col in combined_df.columns if col not in existing_cols_ordered]
    combined_df = combined_df[existing_cols_ordered + other_cols]

    output_dir = os.path.dirname(OUTPUT_EXCEL_FILE)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    combined_df.to_excel(OUTPUT_EXCEL_FILE, index=False)
    print(f"\n--- 6. Evaluation finished. Results saved to: {OUTPUT_EXCEL_FILE} ---")

    calculate_scores(combined_df)

    total_duration = time.time() - start_time
    minutes = int(total_duration // 60)
    seconds = int(total_duration % 60)
    print(f"\n--- Total runtime: {minutes} min {seconds} sec ---")


if __name__ == "__main__":
    main()
