from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pypdf import PdfReader

logger = logging.getLogger(__name__)

STYLE_INSTRUCTIONS = {
    "concise": (
        "Write in a compact style. Prefer short sentences, high information density, "
        "and brief bullet-ready phrasing."
    ),
    "academic": (
        "Write in a polished academic summary style suitable for a university report. "
        "Use formal wording, but still keep the summary readable."
    ),
    "plain": (
        "Write in simple plain English for students who are new to the topic. "
        "Avoid jargon when possible and explain ideas clearly."
    ),
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "with",
    "we",
    "our",
    "their",
    "using",
    "can",
    "also",
    "than",
    "into",
    "such",
    "these",
    "those",
}

SECTION_KEYWORDS = {
    "research_problem": ("problem", "challenge", "goal", "aim", "question", "objective"),
    "methodology": ("method", "approach", "framework", "system", "model", "design", "algorithm"),
    "findings": ("result", "results", "finding", "findings", "improve", "evaluation", "performance"),
    "limitations": ("limit", "limitation", "future", "however", "although", "trade-off", "tradeoff"),
}

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "overview": {"type": "string"},
        "plain_language_summary": {"type": "string"},
        "main_contribution": {"type": "string"},
        "coding_pipeline": {"type": "string"},
        "key_points": {
            "type": "array",
            "items": {"type": "string"},
        },
        "keywords": {
            "type": "array",
            "items": {"type": "string"},
        },
        "sections": {
            "type": "object",
            "properties": {
                "Research Problem": {"type": "string"},
                "Methodology": {"type": "string"},
                "Findings": {"type": "string"},
                "Coding Pipeline": {"type": "string"},
                "Limitations / Future Work": {"type": "string"},
            },
            "required": [
                "Research Problem",
                "Methodology",
                "Findings",
                "Coding Pipeline",
                "Limitations / Future Work",
            ],
            "additionalProperties": False,
        },
    },
    "required": [
        "title",
        "overview",
        "plain_language_summary",
        "main_contribution",
        "coding_pipeline",
        "key_points",
        "keywords",
        "sections",
    ],
    "additionalProperties": False,
}


def summarize_pdf(
    pdf_path: Path,
    model_name: str = "llama3.2:3b",
    summary_style: str = "academic",
) -> dict[str, object]:
    cleaned_text = extract_clean_text(pdf_path)
    return summarize_text(
        cleaned_text,
        model_name=model_name,
        summary_style=summary_style,
    )


def compare_models(
    pdf_path: Path,
    primary_model: str,
    secondary_model: str,
    summary_style: str = "academic",
) -> dict[str, object]:
    cleaned_text = extract_clean_text(pdf_path)
    logger.info(
        "Comparing models on extracted text. primary=%s secondary=%s style=%s characters=%s sentences=%s",
        primary_model,
        secondary_model,
        summary_style,
        len(cleaned_text),
        len(split_sentences(cleaned_text)),
    )
    primary = summarize_text(
        cleaned_text,
        model_name=primary_model,
        summary_style=summary_style,
    )
    secondary = summarize_text(
        cleaned_text,
        model_name=secondary_model,
        summary_style=summary_style,
    )
    return {
        "primary": primary,
        "secondary": secondary,
        "shared_stats": {
            "characters": len(cleaned_text),
            "sentences": len(split_sentences(cleaned_text)),
            "style": summary_style,
        },
    }


def extract_clean_text(pdf_path: Path) -> str:
    raw_text = extract_pdf_text(pdf_path)
    cleaned_text = normalize_whitespace(raw_text)
    if len(cleaned_text) < 200:
        raise ValueError("The extracted PDF text is too short to summarize reliably.")
    logger.info(
        "Extracted PDF text from %s. characters=%s sentences=%s",
        pdf_path,
        len(cleaned_text),
        len(split_sentences(cleaned_text)),
    )
    return cleaned_text


def summarize_text(cleaned_text: str, model_name: str, summary_style: str) -> dict[str, object]:
    logger.info("Starting summarization with model=%s style=%s", model_name, summary_style)
    summary = summarize_with_ollama(
        cleaned_text,
        model_name=model_name,
        summary_style=summary_style,
    )
    summary["stats"] = {
        "characters": len(cleaned_text),
        "sentences": len(split_sentences(cleaned_text)),
        "engine": summary.get("engine", f"Ollama {model_name}"),
        "model": model_name,
        "style": normalize_style(summary_style),
    }
    logger.info(
        "Finished summarization with model=%s style=%s engine=%s",
        model_name,
        summary_style,
        summary["stats"]["engine"],
    )
    return summary


def summarize_with_ollama(text: str, model_name: str, summary_style: str) -> dict[str, object]:
    trimmed_text = text[:18000]
    style_instruction = STYLE_INSTRUCTIONS.get(normalize_style(summary_style), STYLE_INSTRUCTIONS["academic"])
    prompt = (
        "You are a careful research paper summarization assistant for university project demos. "
        "Read the paper text and produce valid JSON only. "
        "Use these top-level keys exactly: "
        "title, overview, plain_language_summary, main_contribution, coding_pipeline, key_points, keywords, sections. "
        "The sections object must contain exactly these keys: "
        "'Research Problem', 'Methodology', 'Findings', 'Coding Pipeline', and 'Limitations / Future Work'. "
        "Writing requirements: "
        "overview should be 2 to 3 sentences; "
        "plain_language_summary should explain the paper in simple words for a student; "
        "main_contribution should be one sentence; "
        "coding_pipeline should summarize the implementation or coding workflow, such as data flow, preprocessing, training, inference, evaluation, or system steps, in 2 to 4 sentences; "
        "key_points should contain 3 to 5 complete bullet-ready statements; "
        "keywords should contain 5 to 8 short phrases; "
        "for 'Research Problem', focus only on the problem itself and do not mention author names, affiliations, or citation-style phrases; "
        "for 'Coding Pipeline', extract concrete procedural steps if the paper describes them, otherwise say that no explicit coding pipeline is described; "
        "rewrite everything in your own words instead of copying the paper sentences; "
        "avoid quotation marks; "
        "avoid copying long phrases from the source text; "
        "compress the ideas into concise academic summary language; "
        f"{style_instruction} "
        "do not invent claims not supported by the text.\n\n"
        "Paper text:\n"
        f"{trimmed_text}"
    )
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "format": "json",
    }
    request_body = json.dumps(payload).encode("utf-8")
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        logger.info("Calling Ollama generate API with model=%s style=%s", model_name, summary_style)
        with urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        fallback = summarize_locally(text)
        fallback["engine"] = f"Local fallback (Ollama HTTP error: {exc.code})"
        logger.warning("Ollama HTTP error for model=%s code=%s", model_name, exc.code)
        return fallback
    except URLError:
        fallback = summarize_locally(text)
        fallback["engine"] = "Local fallback (Ollama not running on localhost:11434)"
        logger.warning("Ollama connection failed for model=%s", model_name)
        return fallback
    except Exception as exc:
        fallback = summarize_locally(text)
        fallback["engine"] = f"Local fallback (unexpected Ollama error: {exc.__class__.__name__})"
        logger.exception("Unexpected Ollama error for model=%s", model_name)
        return fallback

    output_text = body.get("response", "").strip()
    if not output_text:
        fallback = summarize_locally(text)
        fallback["engine"] = "Local fallback (empty Ollama output)"
        logger.warning("Ollama returned empty output for model=%s", model_name)
        return fallback

    parsed = parse_model_json(output_text)
    if parsed is None:
        fallback = summarize_locally(text)
        fallback["engine"] = "Local fallback (invalid JSON from Ollama)"
        logger.warning("Ollama returned invalid JSON for model=%s", model_name)
        return fallback

    normalized = normalize_model_output(parsed, text)
    normalized["engine"] = f"Ollama {model_name}"
    logger.info("Ollama returned valid structured output for model=%s", model_name)
    return normalized


def summarize_locally(text: str) -> dict[str, object]:
    sentences = split_sentences(text)
    top_sentences = rank_sentences(sentences, top_k=5)
    title = extract_title(text)
    return {
        "title": title,
        "overview": " ".join(top_sentences[:2]),
        "plain_language_summary": simplify_summary(top_sentences[:2]),
        "main_contribution": top_sentences[0] if top_sentences else "No clear contribution extracted.",
        "coding_pipeline": infer_coding_pipeline(sentences),
        "key_points": top_sentences[:3],
        "keywords": extract_keywords(text, top_k=8),
        "sections": {
            "Research Problem": pick_section_sentence(sentences, "research_problem"),
            "Methodology": pick_section_sentence(sentences, "methodology"),
            "Findings": pick_section_sentence(sentences, "findings"),
            "Coding Pipeline": infer_coding_pipeline(sentences),
            "Limitations / Future Work": pick_section_sentence(sentences, "limitations"),
        },
    }


def normalize_model_output(parsed: dict[str, object], source_text: str) -> dict[str, object]:
    fallback = summarize_locally(source_text)
    sections = parsed.get("sections", {}) if isinstance(parsed.get("sections"), dict) else {}
    key_points = parsed.get("key_points", [])
    keywords = parsed.get("keywords", [])

    return {
        "title": safe_string(parsed.get("title")) or fallback["title"],
        "overview": rewrite_if_too_extractive(
            safe_string(parsed.get("overview")),
            fallback["overview"],
        ),
        "plain_language_summary": rewrite_if_too_extractive(
            safe_string(parsed.get("plain_language_summary")),
            fallback["plain_language_summary"],
        ),
        "main_contribution": rewrite_if_too_extractive(
            safe_string(parsed.get("main_contribution")),
            fallback["main_contribution"],
        ),
        "coding_pipeline": rewrite_if_too_extractive(
            safe_string(parsed.get("coding_pipeline")),
            fallback["coding_pipeline"],
        ),
        "key_points": normalize_generated_points(
            normalize_string_list(key_points),
            fallback["key_points"],
        ),
        "keywords": normalize_string_list(keywords) or fallback["keywords"],
        "sections": {
            "Research Problem": rewrite_if_too_extractive(
                safe_string(sections.get("Research Problem")),
                fallback["sections"]["Research Problem"],
            ),
            "Methodology": rewrite_if_too_extractive(
                safe_string(sections.get("Methodology")),
                fallback["sections"]["Methodology"],
            ),
            "Findings": rewrite_if_too_extractive(
                safe_string(sections.get("Findings")),
                fallback["sections"]["Findings"],
            ),
            "Coding Pipeline": rewrite_if_too_extractive(
                safe_string(sections.get("Coding Pipeline")),
                fallback["sections"]["Coding Pipeline"],
            ),
            "Limitations / Future Work": rewrite_if_too_extractive(
                safe_string(sections.get("Limitations / Future Work")),
                fallback["sections"]["Limitations / Future Work"],
            ),
        },
    }


def safe_string(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def normalize_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    items = [item.strip() for item in value if isinstance(item, str) and item.strip()]
    return items[:8]


def normalize_generated_points(points: list[str], fallback_points: list[str]) -> list[str]:
    if not points:
        return fallback_points
    rewritten = [rewrite_if_too_extractive(point, fallback_points[min(i, len(fallback_points) - 1)]) for i, point in enumerate(points)]
    cleaned = [point for point in rewritten if point]
    return cleaned[:8] or fallback_points


def rewrite_if_too_extractive(candidate: str, fallback_text: str) -> str:
    if not candidate:
        return fallback_text

    cleaned = candidate.strip()
    if len(cleaned.split()) > 45:
        cleaned = shorten_text(cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.replace('"', "")

    # Light paraphrase pass to reduce "copied sentence" feel even when the model
    # stays too close to the paper wording.
    replacements = {
        r"\bthis paper proposes\b": "the work proposes",
        r"\bthis paper presents\b": "the work presents",
        r"\bwe propose\b": "the authors propose",
        r"\bwe present\b": "the authors present",
        r"\bwe introduce\b": "the study introduces",
        r"\bthe results show that\b": "the results indicate that",
        r"\bin this paper\b": "in this study",
        r"\bour approach\b": "the proposed approach",
    }
    for pattern, replacement in replacements.items():
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)

    return cleaned or fallback_text


def shorten_text(text: str, max_words: int = 36) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(",;:") + "..."


def parse_model_json(output_text: str) -> dict[str, object] | None:
    candidates = [
        output_text.strip(),
        strip_code_fences(output_text).strip(),
    ]

    extracted = extract_json_object(output_text)
    if extracted:
        candidates.append(extracted)
        candidates.append(strip_code_fences(extracted).strip())

    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)

        for variant in build_json_variants(candidate):
            try:
                parsed = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_object(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return ""
    return text[start : end + 1]


def build_json_variants(candidate: str) -> list[str]:
    variants = [candidate]

    compact = candidate.replace("\r", " ").replace("\n", " ").strip()
    if compact != candidate:
        variants.append(compact)

    # Some local models add trailing commas before closing braces/brackets.
    no_trailing_commas = re.sub(r",\s*([}\]])", r"\1", compact)
    if no_trailing_commas not in variants:
        variants.append(no_trailing_commas)

    return variants


def normalize_style(style: str) -> str:
    return style if style in STYLE_INSTRUCTIONS else "academic"


def simplify_summary(sentences: list[str]) -> str:
    if not sentences:
        return "No simple summary available."
    text = " ".join(sentences)
    replacements = {
        "methodology": "method",
        "evaluation": "testing",
        "performance": "results",
        "architecture": "system design",
        "framework": "system",
    }
    simplified = text
    for source, target in replacements.items():
        simplified = re.sub(source, target, simplified, flags=re.IGNORECASE)
    return simplified


def infer_coding_pipeline(sentences: list[str]) -> str:
    pipeline_keywords = (
        "dataset",
        "data",
        "preprocess",
        "preprocessing",
        "train",
        "training",
        "fine-tune",
        "finetune",
        "infer",
        "inference",
        "evaluate",
        "evaluation",
        "implementation",
        "pipeline",
        "framework",
        "algorithm",
        "system",
        "deploy",
    )
    pipeline_sentences = []
    for sentence in sentences:
        lowered = sentence.lower()
        if any(keyword in lowered for keyword in pipeline_keywords):
            pipeline_sentences.append(sentence)
        if len(pipeline_sentences) == 3:
            break

    if not pipeline_sentences:
        return "No explicit coding pipeline is clearly described in the extracted PDF text."

    return " ".join(pipeline_sentences)
def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_title(text: str) -> str:
    lines = [line.strip() for line in re.split(r"(?<=[.?!])\s+", text[:1500]) if line.strip()]
    if lines:
        return lines[0][:180]
    return "Untitled Paper"


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    cleaned = []
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 40:
            continue
        if len(sentence.split()) < 7:
            continue
        cleaned.append(sentence)
    return cleaned


def tokenize(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower())
        if word not in STOPWORDS
    ]


def rank_sentences(sentences: list[str], top_k: int) -> list[str]:
    frequencies = Counter(tokenize(" ".join(sentences)))
    scored = []
    for sentence in sentences:
        words = tokenize(sentence)
        if not words:
            continue
        score = sum(frequencies[word] for word in words) / len(words)
        scored.append((score, sentence))

    scored.sort(key=lambda item: item[0], reverse=True)
    best = [sentence for _, sentence in scored[:top_k]]
    return best or sentences[:top_k]


def extract_keywords(text: str, top_k: int) -> list[str]:
    frequencies = Counter(tokenize(text))
    return [word for word, _ in frequencies.most_common(top_k)]


def pick_section_sentence(sentences: list[str], section_name: str) -> str:
    keywords = SECTION_KEYWORDS[section_name]
    for sentence in sentences:
        lowered = sentence.lower()
        if any(keyword in lowered for keyword in keywords):
            return sentence
    return "No clear sentence found for this section in the extracted PDF text."
