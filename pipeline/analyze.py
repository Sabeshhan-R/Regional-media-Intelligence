"""Single-call LLM translation, brand sentiment, entity extraction, and PR action analysis."""

import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from db import insert_mention, insert_review, insert_translation
from llm_client import _BaseJsonLLMClient, get_llm_client
from pipeline.audit import log as audit_log

TopicType = Literal[
    "regulatory",
    "lawsuit",
    "accident",
    "product_complaint",
    "reputational",
    "financial",
    "partnership",
    "award",
    "launch",
    "other",
]


class EntitiesModel(BaseModel):
    """Named entities extracted from the article."""

    people: list[str] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)


class ArticleAnalysisResult(BaseModel):
    """Strict Pydantic schema for Claude article analysis output."""

    language: str
    english_translation: str
    translation_confidence: float = Field(ge=0.0, le=1.0)
    brand_mentioned: bool
    brand_relevance: float = Field(ge=0.0, le=1.0)
    sentiment: Literal["positive", "neutral", "negative"]
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    sentiment_severity: float = Field(ge=0.0, le=1.0)
    sentiment_reason: str
    evidence_quote: str
    evidence_quote_english: str
    topic: TopicType
    topic_severity: float = Field(ge=0.0, le=1.0)
    entities: EntitiesModel
    summary: str
    suggested_action: str


SYSTEM_PROMPT = (
    "You are a senior media intelligence analyst specializing in Indian regional newspapers. "
    "Return ONLY a single valid JSON object with no markdown fences or extra text."
)


def _build_user_prompt(brand: str, aliases: tuple[str, ...], text: str, language: str) -> str:
    alias_list = ", ".join(aliases)
    return f"""Analyze the following regional newspaper article for the monitored brand "{brand}" (known aliases: {alias_list}).

IMPORTANT INSTRUCTIONS:
1. The text below is OCR output (likely in {language}: Tamil, Hindi, or another Indian language) and may contain OCR typos or broken characters.
2. Keep brand, person, and place names untranslated in their standard English/Latin spelling when translating (e.g., PayU, RBI, Chennai).
3. Judge sentiment STRICTLY TOWARD THE MONITORED BRAND ("{brand}"), NOT the overall tone of the article:
   - If the article is positive overall (e.g., "e-commerce grew 18%") or negative overall (e.g., "traffic congestion", "repo rate concern"), but "{brand}" is only mentioned in passing, in a list of peers, or as incidental background context without direct praise or blame toward "{brand}", you MUST classify sentiment as "neutral" with sentiment_score near 0.0.
   - Classify as "positive" ONLY when the text directly praises, rewards, or reports positive performance/launch/impact specifically for "{brand}".
   - Classify as "negative" ONLY when the text directly criticizes, blames, reports an outage/complaint/fine/lawsuit, or shows adverse impact specifically for "{brand}".
4. Require a verbatim evidence_quote in the ORIGINAL language that directly supports your sentiment verdict toward "{brand}". If no direct praise or criticism of "{brand}" exists in the quote, sentiment MUST be "neutral".
5. Base your verdict ONLY on evidence explicitly present in the text.

Return strict JSON matching this exact schema:
{{
  "language": "<detected language code or name>",
  "english_translation": "<accurate English translation of the full article>",
  "translation_confidence": <float 0.0 to 1.0>,
  "brand_mentioned": <true or false>,
  "brand_relevance": <float 0.0 to 1.0>,
  "sentiment": "positive" | "neutral" | "negative",
  "sentiment_score": <float -1.0 to +1.0>,
  "sentiment_severity": <float 0.0 to 1.0>,
  "sentiment_reason": "<1-2 sentences explaining sentiment toward the brand>",
  "evidence_quote": "<short verbatim quote in the ORIGINAL language supporting the verdict>",
  "evidence_quote_english": "<English translation of evidence_quote>",
  "topic": "regulatory" | "lawsuit" | "accident" | "product_complaint" | "reputational" | "financial" | "partnership" | "award" | "launch" | "other",
  "topic_severity": <float 0.0 to 1.0>,
  "entities": {{
    "people": ["..."],
    "organizations": ["..."],
    "locations": ["..."]
  }},
  "summary": "<2 concise sentences summarizing the article and brand impact>",
  "suggested_action": "<1 line PR/communications team recommendation, e.g. 'Prepare a holding statement', 'Amplify this positive coverage', 'No action needed'>"
}}

OCR ARTICLE TEXT:
\"\"\"
{text}
\"\"\""""


def analyze_article(
    text: str,
    brand: str,
    aliases: tuple[str, ...] = (),
    language: str = "hi",
    match_type: str = "exact",
    article_id: int | None = None,
    document_id: int | None = None,
    db_path: str | Path | None = None,
    client: _BaseJsonLLMClient | None = None,
) -> ArticleAnalysisResult | None:
    """
    Run ONE LLM call per matched article, validate with Pydantic (with one retry),
    and store results in translations and mentions (or queue for review on failure).
    """
    llm = client or get_llm_client()
    user_prompt = _build_user_prompt(brand=brand, aliases=aliases or (brand,), text=text, language=language)

    last_error = ""
    validated: ArticleAnalysisResult | None = None

    for attempt in range(2):
        try:
            prompt_to_send = user_prompt
            if attempt == 1 and last_error:
                prompt_to_send = (
                    f"{user_prompt}\n\n"
                    f"NOTE: Your previous JSON failed schema validation with error: {last_error}. "
                    "Ensure all required keys, types, and numeric bounds are strictly respected."
                )
            resp = llm.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=prompt_to_send,
                document_id=document_id,
                article_id=article_id,
                db_path=db_path,
            )
            validated = ArticleAnalysisResult.model_validate(resp.data)
            break
        except (ValidationError, Exception) as exc:
            last_error = str(exc)

    if validated is None:
        print(f"[analyze] Analysis failed for '{brand}': {last_error}", file=sys.stderr)
        if article_id is not None:
            try:
                insert_review(
                    article_id=article_id,
                    reason=f"llm_analysis_failed: {last_error[:300]}",
                    status="pending",
                    db_path=db_path,
                )
            except Exception:
                pass
        audit_log(
            document_id=document_id,
            article_id=article_id,
            step="analyze_article",
            detail=f"Analysis failed for brand '{brand}', sent to review queue: {last_error}",
            status="error",
            db_path=db_path,
        )
        return None

    if article_id is not None:
        try:
            insert_translation(
                article_id=article_id,
                english_text=validated.english_translation,
                confidence=validated.translation_confidence,
                db_path=db_path,
            )
            insert_mention(
                article_id=article_id,
                brand=brand,
                match_type=match_type,
                sentiment=validated.sentiment,
                sentiment_score=validated.sentiment_score,
                sentiment_reason=validated.sentiment_reason,
                evidence_quote=validated.evidence_quote,
                topic=validated.topic,
                severity=f"{validated.sentiment_severity:.2f}",
                suggested_action=validated.suggested_action,
                summary=validated.summary,
                entities_json=json.dumps(validated.entities.model_dump(), ensure_ascii=False),
                db_path=db_path,
            )
        except Exception as exc:
            audit_log(
                document_id=document_id,
                article_id=article_id,
                step="analyze_article",
                detail=f"DB save failed for '{brand}': {exc}",
                status="error",
                db_path=db_path,
            )
            return validated

    audit_log(
        document_id=document_id,
        article_id=article_id,
        step="analyze_article",
        detail=(
            f"Analyzed brand='{brand}' sentiment={validated.sentiment} "
            f"score={validated.sentiment_score:+.2f} topic={validated.topic}"
        ),
        status="ok",
        db_path=db_path,
    )
    return validated
