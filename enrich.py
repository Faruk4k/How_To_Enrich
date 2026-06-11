from openai import OpenAI
import pandas as pd
import json

client = OpenAI()

df = pd.read_csv("scraper_export.csv")

schema = {
    "type": "object",
    "properties": {
        "state_relevant": {
            "type": "string",
            "enum": ["yes", "no", "unsure"]
        },
        "state_actor": {
            "type": "string"
        },
        "relationship_type": {
            "type": "string",
            "enum": [
                "regulation",
                "funding_and_resources",
                "alignment_with_state_priorities",
                "university_as_governance_actor",
                "unclear",
                "none"
            ]
        },
        "evidence_quote": {
            "type": "string"
        },
        "explanation": {
            "type": "string"
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"]
        }
    },
    "required": [
        "state_relevant",
        "state_actor",
        "relationship_type",
        "evidence_quote",
        "explanation",
        "confidence"
    ],
    "additionalProperties": False
}

def enrich_chunk(row):
    prompt = f"""
Page title: {row["page_title"]}
University: {row["university"]}
Country: {row["country"]}

Text:
{row["content_text"]}

Task:
Decide whether the text mentions a state actor, public authority,
regulator, public policy, or public funding instrument.

Then classify the university-state relationship.
Use only the allowed categories.
Return only the structured JSON.
"""

    response = client.responses.create(
        model="YOUR_APPROVED_OPENAI_MODEL",
        input=[
            {
                "role": "system",
                "content": "You are a research coding assistant. Follow the codebook exactly."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "university_state_enrichment",
                "schema": schema,
                "strict": True
            }
        }
    )

    return json.loads(response.output_text)

results = []

for _, row in df.iterrows():
    coded = enrich_chunk(row)
    coded["doc_id"] = row["doc_id"]
    coded["chunk_id"] = row["chunk_id"]
    coded["url"] = row["url"]
    results.append(coded)

enriched_df = pd.DataFrame(results)

final_df = df.merge(
    enriched_df,
    on=["doc_id", "chunk_id", "url"],
    how="left"
)

final_df.to_csv("enriched_scraper_results.csv", index=False)
