# Text Summarization and Question Answering Using Transformers

A Python-based natural language processing project that uses pretrained transformer models to generate concise summaries and extract answers from user-provided text. The project demonstrates two NLP tasks through an interactive, prompt-based workflow.

## Features

- Abstractive text summarization using T5-small.
- Extractive question answering with a DistilBERT model trained on SQuAD.
- Interactive input for source text, context, and questions.
- Beam-search decoding for summary generation.
- Pretrained model inference using Hugging Face Transformers.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application logic |
| Hugging Face Transformers | Model loading and inference |
| PyTorch | Tensor computation |
| SentencePiece | T5 tokenization |
| Google Colab | Notebook execution environment |

The original setup also installs the `datasets` package, although the reviewed script does not import or use it directly.

## Models Used

| Task | Model |
| --- | --- |
| Summarization | [`t5-small`](https://huggingface.co/t5-small) |
| Question answering | [`distilbert-base-uncased-distilled-squad`](https://huggingface.co/distilbert-base-uncased-distilled-squad) |

## Workflow

```mermaid
flowchart TD
    A[User input text] --> B[T5 tokenizer]
    B --> C[T5-small generation]
    C --> D[Decoded summary]
    E[Context paragraph and question] --> F[DistilBERT QA pipeline]
    F --> G[Extracted answer]
```

The script prefixes the summarization input with a task instruction and tokenizes it to a maximum of 512 tokens. T5 generates a summary using four beams, a minimum generation length of 25 tokens, and a maximum of 50 tokens. The question-answering stage separately asks for a context paragraph and question, then returns an answer span extracted from that context. It does not automatically reuse the earlier summary.

## Repository Structure

```text
Text-summarization-Question-Answering/
└── intelligent_text_summarization_and_question_answering_system_using_transformers.py
```

## Getting Started

### Option 1: Google Colab

The source is exported from a Colab notebook and contains a notebook-specific `!pip install` command. Copy the code into a Colab notebook, or use the original notebook linked in the script if you have access. Run the installation and inference cells in order.

### Option 2: Run locally

Clone the repository:

```bash
git clone https://github.com/SakthiGobika/Text-summarization-Question-Answering.git
cd Text-summarization-Question-Answering
```

Install dependencies in a Python environment:

```bash
python -m pip install transformers datasets torch sentencepiece
```

Before running the script locally, remove or comment out the notebook-specific line beginning with `!pip install`. It is not valid syntax in a standard Python script.

```bash
python intelligent_text_summarization_and_question_answering_system_using_transformers.py
```

An internet connection is required on the first run to download uncached pretrained models. No API key is referenced in the reviewed source code.

## Usage Example

1. Enter a passage to summarize and review the generated summary.
2. Enter a context paragraph for question answering.
3. Enter a question whose answer appears in that context.

Illustrative question-answering example:

```text
Context: Python is a programming language used in data science and web development.
Question: Which programming language is mentioned?
Expected answer: Python
```

This is an illustrative example, not a recorded execution result.

## Current Limitations

- Summarization input is truncated after 512 tokens; longer documents are not processed in chunks.
- Answers are extracted from the supplied context, rather than generated from external knowledge.
- The QA pipeline is initialized twice in the current script; one initialization is sufficient.
- No fine-tuning workflow, model evaluation metrics, web interface, or API is included in the reviewed implementation.
- The dependency versions are not pinned.

## Future Enhancements

- Add chunk-based summarization for longer documents.
- Reuse a single question-answering pipeline instance.
- Support an optional shared context for both NLP tasks.
- Add evaluation datasets and task-specific metrics.
- Provide a web interface or API and a reproducible dependency file.
