# PDF Evaluation Script

## Files

- `eval_pdf.py`: evaluation script for paper submission.

## Workflow

1. Load questions from a Parquet file with streaming mode.
2. Group samples by the `PDF` field.
3. Convert each PDF into page images.
4. Send all page images and grouped questions to an OpenAI-compatible multimodal chat API.
5. Parse the model response as a JSON list of answer dictionaries.
6. Evaluate answers by question type:
   - `single_choice` and `multiple_choice`: exact option-set matching.
   - `numerical_precise`: exact numeric matching.
   - `numerical_approximate`: relative error within 5%.
   - `open_ended`: LLM-as-a-judge scoring.
7. Save per-question results to an Excel file and print aggregate metrics.

## Open-Ended Scoring

Open-ended answers are scored by three judge models through the same OpenAI-compatible chat-completions interface used for answer generation. Each judge is asked to output a single integer from 0 to 5. The final open-ended score is the average of all valid judge scores. If all judge calls fail or no valid score is returned, the score is set to `-1`.

## Configuration

Before running the script, edit the configuration block at the top of `eval_pdf.py`:

- `model`: answer-generation model name.
- `api_key`: API key for the answer-generation and judge clients. It is intentionally empty in the submission version.
- `base_url`: OpenAI-compatible base URL for answer generation. It is intentionally empty in the submission version.
- `base_url_eval`: OpenAI-compatible base URL for judge scoring. It is intentionally empty in the submission version.
- `JUDGE_MODELS`: three judge model names used for open-ended scoring.
- `INPUT_PARQUET_FILE`: input Parquet dataset path.
- `OUTPUT_EXCEL_FILE`: output Excel path.
- `PDF_BASE_DIRECTORY`: directory containing PDF files.
- `NUM_PROCESSES`: number of worker processes.

The input Parquet file is expected to contain at least these columns: `Q_id`, `PDF`, `question_type`, `question`, `option`, `answer`, `domain`, `size`, and `reasoning_type`.

## Dependencies

The script depends on:

- `pandas`
- `datasets`
- `openai`
- `pdf2image`
- `Pillow`
- `tqdm`
- `openpyxl`

`pdf2image` also requires a local Poppler installation available on the system path.

## Run

After filling in local paths and API settings, run:

```bash
python eval_pdf.py
```

The script writes the detailed results to `OUTPUT_EXCEL_FILE` and prints a summary report in the terminal.


# BBox PDF Evaluation Script

`eval_bbox.py` is the anonymized submission version of the bounding-box evaluation pipeline.

## Workflow

1. Stream question samples from a Parquet file.
2. Group samples by the `PDF` field.
3. Resolve each PDF path from `PDF_BASE_DIRECTORY`.
4. Convert each PDF into page images.
5. Read `BBOX_TXT_PATH` and look up the bounding boxes for the current PDF.
6. Overlay red rectangles on the matched page regions.
7. Send all annotated page images and grouped questions to an OpenAI-compatible multimodal chat API.
8. Parse the returned JSON answer list.
9. Score each answer by question type and save the per-question results to Excel.

## Open-Ended Scoring

Open-ended answers are judged by three models through the same OpenAI-compatible chat-completions interface. Each judge returns one integer score from `0` to `5`. The final score is the average of all valid judge scores. If no valid score is returned, the result is `-1`.

## Configuration

Update the configuration block at the top of `eval_bbox.py` before running:

- `model`: answer-generation model name.
- `api_key`: API key, intentionally empty in the anonymized version.
- `base_url`: answer-generation base URL, intentionally empty in the anonymized version.
- `base_url_eval`: judge base URL, intentionally empty in the anonymized version.
- `JUDGE_MODELS`: three judge model names.
- `INPUT_PARQUET_FILE`: input Parquet file path.
- `OUTPUT_EXCEL_FILE`: output Excel file path.
- `PDF_BASE_DIRECTORY`: directory containing source PDFs.
- `BBOX_TXT_PATH`: bounding-box mapping file.
- `NUM_PROCESSES`: worker-process count.

## Expected Data

The input Parquet file should contain at least:

- `Q_id`
- `PDF`
- `question_type`
- `question`
- `option`
- `answer`
- `domain`
- `size`
- `reasoning_type`

The bbox text file is expected to map a PDF name to page-level box coordinates.

## Dependencies

- `pandas`
- `datasets`
- `openai`
- `pdf2image`
- `Pillow`
- `tqdm`
- `openpyxl`

`pdf2image` also requires a local Poppler installation available on the system path.

## Run

```bash
python eval_bbox.py
```

# Chart Image Evaluation Script

`eval_chart.py` is the anonymized submission version of the chart-image evaluation pipeline.

## Workflow

1. Stream question samples from a Parquet file.
2. Group samples by the `PDF` field.
3. Resolve the chart-image folder for each grouped sample from `IMAGE_BASE_DIRECTORY`.
4. Load all PNG files in natural page order.
5. Send the chart images and grouped questions to an OpenAI-compatible multimodal chat API.
6. Parse the returned JSON answer list.
7. Score each answer by question type and save the per-question results to Excel.

## Open-Ended Scoring

Open-ended answers are judged by three models through the same OpenAI-compatible chat-completions interface. Each judge returns one integer score from `0` to `5`. The final score is the average of all valid judge scores. If no valid score is returned, the result is `-1`.

## Configuration

Update the configuration block at the top of `eval_chart.py` before running:

- `model`: answer-generation model name.
- `api_key`: API key, intentionally empty in the anonymized version.
- `base_url`: answer-generation base URL, intentionally empty in the anonymized version.
- `base_url_eval`: judge base URL, intentionally empty in the anonymized version.
- `JUDGE_MODELS`: three judge model names.
- `INPUT_PARQUET_FILE`: input Parquet file path.
- `OUTPUT_EXCEL_FILE`: output Excel file path.
- `IMAGE_BASE_DIRECTORY`: directory containing one PNG folder per sample or PDF.
- `NUM_PROCESSES`: worker-process count.

## Expected Data

The input Parquet file should contain at least:

- `Q_id`
- `PDF`
- `question_type`
- `question`
- `option`
- `answer`
- `domain`
- `size`
- `reasoning_type`

Each subdirectory inside `IMAGE_BASE_DIRECTORY` is expected to be named by the `PDF` field and contain ordered PNG chart images.

## Dependencies

- `pandas`
- `datasets`
- `openai`
- `tqdm`
- `openpyxl`

## Run

```bash
python eval_chart.py
```


