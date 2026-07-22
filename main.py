import os
import json
import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AIPIPE_BASE_URL = "https://aipipe.org/openai/v1"
AIPIPE_TOKEN = os.environ.get("AIPIPE_TOKEN", "")
MODEL = "gpt-4o-mini"

ENTITY_TYPES = "Person, Organization, Product, Framework"
RELATION_TYPES = "FOUNDED, DEVELOPED, INTEGRATED_INTO, HIRED, AUTHORED"


async def call_llm(system_prompt: str, user_prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {AIPIPE_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=25) as client:
        resp = await client.post(f"{AIPIPE_BASE_URL}/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


def parse_json_relaxed(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


@app.exception_handler(Exception)
async def general_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=200, content={"error": "processing_failed"})


@app.get("/")
def health():
    return {"status": "ok", "service": "graphrag-api"}


class ExtractGraphRequest(BaseModel):
    chunk_id: str = ""
    text: str = ""


@app.post("/extract-graph")
async def extract_graph(payload: ExtractGraphRequest):
    if not payload.text.strip():
        return {"entities": [], "relationships": []}

    system = (
        f"You extract a knowledge graph from a short passage of text. "
        f"Allowed entity types: {ENTITY_TYPES}. "
        f"Primary relationship types: {RELATION_TYPES} -- but if the text clearly expresses a "
        "different relationship (e.g. 'created'), use the closest matching label from that list "
        "(e.g. map 'created' to FOUNDED for organizations or DEVELOPED for products/frameworks). "
        "Use ONLY information explicitly stated in the text -- never invent facts. "
        "Return ONLY valid JSON, no markdown fences, no explanation, in exactly this schema: "
        '{"entities": [{"name": "...", "type": "Person|Organization|Product|Framework"}], '
        '"relationships": [{"source": "...", "target": "...", "relation": "FOUNDED|DEVELOPED|INTEGRATED_INTO|HIRED|AUTHORED"}]}'
    )
    user = f"Text:\n{payload.text}"

    try:
        content = await call_llm(system, user)
        data = parse_json_relaxed(content)
        entities = data.get("entities", [])
        relationships = data.get("relationships", [])
    except Exception:
        entities, relationships = [], []

    return {"entities": entities, "relationships": relationships}


class GraphQueryRequest(BaseModel):
    question: str = ""
    graph: Dict[str, Any] = {}


@app.post("/graph-query")
async def graph_query(payload: GraphQueryRequest):
    relationships = (payload.graph or {}).get("relationships", [])
    if not payload.question.strip() or not relationships:
        return {"answer": "I don't know", "reasoning_path": [], "hops": 0}

    edges_text = "\n".join(
        f"{r.get('source')} --{r.get('relation')}--> {r.get('target')}"
        for r in relationships
        if isinstance(r, dict)
    )

    system = (
        "You answer questions using ONLY the knowledge graph edges given below -- never use "
        "outside knowledge. Perform multi-hop reasoning by following edges across entities. "
        "Return ONLY valid JSON in exactly this schema: "
        '{"answer": "...", "reasoning_path": ["Node1", "Node2", ...], "hops": <int>}. '
        "reasoning_path lists every node visited along your reasoning walk, in order, from the "
        "entity nearest the question to the final answer entity. hops is the number of edges "
        "traversed to reach the answer. If the edges do not contain enough information to answer, "
        "return exactly {\"answer\": \"I don't know\", \"reasoning_path\": [], \"hops\": 0}."
    )
    user = f"Graph edges:\n{edges_text}\n\nQuestion: {payload.question}"

    try:
        content = await call_llm(system, user)
        data = parse_json_relaxed(content)
        if "answer" not in data:
            raise ValueError("missing answer")
    except Exception:
        data = {"answer": "I don't know", "reasoning_path": [], "hops": 0}

    return data


class CommunitySummaryRequest(BaseModel):
    community_id: str = ""
    entities: List[str] = []
    relationships: List[Any] = []


@app.post("/community-summary")
async def community_summary(payload: CommunitySummaryRequest):
    if not payload.entities:
        return {"community_id": payload.community_id, "summary": ""}

    rel_text = "; ".join(str(r) for r in payload.relationships)
    system = (
        "Summarize the given community of entities and relationships in 1-3 concise sentences. "
        "Use ONLY the information provided -- never invent facts. Return ONLY valid JSON in "
        'exactly this schema: {"community_id": "...", "summary": "..."}.'
    )
    user = (
        f"Community ID: {payload.community_id}\n"
        f"Entities: {', '.join(payload.entities)}\n"
        f"Relationships: {rel_text}"
    )

    try:
        content = await call_llm(system, user)
        data = parse_json_relaxed(content)
        data["community_id"] = payload.community_id
    except Exception:
        data = {"community_id": payload.community_id, "summary": ""}

    return data
