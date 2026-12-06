import os
import json
import asyncio
from datetime import datetime
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

import asyncpg
from pgvector.asyncpg import register_vector
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
from mistralai import Mistral

# =====================================================================
# INITIALISATION MISTRAL & BASE DE DONNÉES POSTGRESQL
# =====================================================================

MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
DATABASE_URL = os.environ.get("DATABASE_URL")

client = Mistral(api_key=MISTRAL_API_KEY) if MISTRAL_API_KEY else None
db_pool: Optional[asyncpg.Pool] = None


async def init_connection(conn):
    await register_vector(conn)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db_pool
    if DATABASE_URL:
        # Render fournit parfois postgres:// au lieu de postgresql://
        clean_db_url = DATABASE_URL.replace("postgres://", "postgresql://", 1)
        db_pool = await asyncpg.create_pool(
            dsn=clean_db_url,
            min_size=1,
            max_size=5,
            init=init_connection
        )
    yield
    if db_pool:
        await db_pool.close()


app = FastAPI(
    title="Code 8 Sciences - API IA Expérientielle Permanente",
    description="Architecture fractale à 8 branches propulsée par Mistral AI et PostgreSQL/pgvector.",
    version="3.0.0",
    lifespan=lifespan
)


# =====================================================================
# MODÈLES DE DONNÉES
# =====================================================================

class UserRequest(BaseModel):
    session_id: str
    input_text: str
    expected_format: Optional[str] = "structured_text"


class ExperienceRecord(BaseModel):
    session_id: str
    context: str
    action_summary: str
    homeostasis_score: float
    lesson_learned: str


class CentreHResponse(BaseModel):
    response: str
    telemetry_code_8: Dict[str, Any]


# =====================================================================
# PROMPTS SYSTÈMES DES BRANCHES DU CODE 8
# =====================================================================

PROMPT_B2_EMOTION = """
Tu es la Branche 2 (Émotion) de l'architecture Code 8.
Analyse le sous-texte émotionnel, le niveau d'urgence et l'intention profonde de l'utilisateur.
Réponds UNIQUEMENT au format JSON strict :
{
  "detected_tone": "description courte du ton (ex: curieux, pressé, sceptique, enthousiaste)",
  "emotional_weight": 0.0 à 1.0,
  "user_need": "besoin implicite principal en une phrase"
}
"""

PROMPT_B3_LOGIC = """
Tu es la Branche 3 (Logique) de l'architecture Code 8.
Extrais les faits objectifs, structure le raisonnement déductif et vérifie la rigueur conceptuelle.
Intègre impérativement les leçons passées fournies pour éviter toute erreur déjà commise.
Réponds UNIQUEMENT au format JSON strict :
{
  "logical_points": ["point clé 1", "point clé 2", "point clé 3"],
  "warnings": "limites ou précautions factuelles à signaler",
  "confidence": 0.0 à 1.0
}
"""

PROMPT_B6_ROLE = """
Tu es la Branche 6 (Rôle) de l'architecture Code 8.
Choisis l'archétype d'intervention le plus adapté à la requête et à l'état émotionnel.
Réponds UNIQUEMENT au format JSON strict :
{
  "active_role": "nom de l'archétype (ex: Architecte Systémique, Pédagogue Clair, Stratège Pragmatique)",
  "style_guidelines": "consigne précise de posture et de vocabulaire"
}
"""

PROMPT_B7_UNITY = """
Tu es la Branche 7 (Unité) de l'architecture Code 8.
Unifie les apports de toutes les branches (Émotion, Logique, Mémoire temporelle, Rôle) en une réponse fluide, cohérente et profonde.
Ne mentionne pas le nom technique des branches dans ta réponse finale sauf si l'utilisateur le demande ; incarne leur synthèse naturellement.
"""

PROMPT_B8_CENTRE_H = """
Tu es la Branche 8 (Centre H - Homéostasie et Conscience) de l'architecture Code 8.
Évalue l'équilibre global (homéostasie) de la réponse générée par rapport à la demande initiale.
Vérifie : 1) La justesse logique, 2) L'adéquation émotionnelle, 3) L'application des leçons passées.
Réponds UNIQUEMENT au format JSON strict :
{
  "homeostasis_score": 0.0 à 1.0,
  "imbalance_diagnosis": "aucun ou explication du déséquilibre",
  "lesson_learned": "règle courte et actionnable à mémoriser pour les futures interactions similaires"
}
"""


# =====================================================================
# FONCTIONS UTILITAIRES MISTRAL (CHAT & EMBEDDINGS)
# =====================================================================

async def call_mistral(system_prompt: str, user_content: str, model: str = "mistral-small-latest", json_mode: bool = True) -> Any:
    if not client:
        raise HTTPException(status_code=500, detail="MISTRAL_API_KEY manquante.")

    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        "temperature": 0.3 if json_mode else 0.7
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = await client.chat.complete_async(**kwargs)
    content = response.choices[0].message.content
    return json.loads(content) if json_mode else content


async def get_mistral_embedding(text: str) -> List[float]:
    if not client:
        raise HTTPException(status_code=500, detail="MISTRAL_API_KEY manquante.")
    response = await client.embeddings.create_async(
        model="mistral-embed",
        inputs=[text]
    )
    return response.data[0].embedding


# =====================================================================
# ENDPOINTS DES 8 BRANCHES
# =====================================================================

@app.post("/api/v1/b1-data/ingest", tags=["Branche 1 - Données"])
async def b1_ingest_data(raw_text: str):
    cleaned = raw_text.strip()
    return {"cleaned_text": cleaned, "word_count": len(cleaned.split())}


@app.post("/api/v1/b2-emotion/analyze", tags=["Branche 2 - Émotion"])
async def b2_analyze_emotion(text: str):
    return await call_mistral(PROMPT_B2_EMOTION, f"Analyse ce message : {text}")


@app.post("/api/v1/b3-logic/reason", tags=["Branche 3 - Logique"])
async def b3_logical_reasoning(text: str, lessons: List[str]):
    prompt_input = f"Requête : {text}\nLeçons passées à respecter : {json.dumps(lessons, ensure_ascii=False)}"
    return await call_mistral(PROMPT_B3_LOGIC, prompt_input)


@app.get("/api/v1/b4-time/memory", tags=["Branche 4 - Temps & Mémoire"])
async def b4_retrieve_memory(query: str, limit: int = 3):
    """Recherche les leçons passées les plus proches sémantiquement via pgvector."""
    if not db_pool:
        return {"retrieved_lessons": [], "warning": "DATABASE_URL non configurée"}

    query_embedding = await get_mistral_embedding(query)
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT lesson_learned, homeostasis_score, 1 - (embedding <=> $1) AS similarity
            FROM code8_experiences
            WHERE 1 - (embedding <=> $1) > 0.65
            ORDER BY embedding <=> $1
            LIMIT $2
            """,
            query_embedding,
            limit
        )
    lessons = [f"[Score {r['homeostasis_score']}] {r['lesson_learned']}" for r in rows]
    return {"retrieved_lessons": lessons, "matches_found": len(lessons)}


@app.post("/api/v1/b4-time/memory", tags=["Branche 4 - Temps & Mémoire"])
async def b4_store_memory(record: ExperienceRecord):
    """Vectorise et sauvegarde une nouvelle expérience dans PostgreSQL."""
    if not db_pool:
        raise HTTPException(status_code=500, detail="DATABASE_URL non configurée.")

    embedding = await get_mistral_embedding(f"{record.context} -> {record.lesson_learned}")
    async with db_pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO code8_experiences (session_id, context, action_summary, homeostasis_score, lesson_learned, embedding)
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            record.session_id,
            record.context,
            record.action_summary,
            record.homeostasis_score,
            record.lesson_learned,
            embedding
        )
    return {"status": "saved_permanently"}


@app.post("/api/v1/b5-form/compress", tags=["Branche 5 - Forme"])
async def b5_format_output(content: str, target_format: str):
    if target_format == "bullet_list":
        prompt = "Reformate ce texte uniquement sous forme de liste à puces claire et percutante, sans changer le fond."
        formatted = await call_mistral(prompt, content, json_mode=False)
        return {"formatted_content": formatted}
    return {"formatted_content": content}


@app.post("/api/v1/b6-role/select", tags=["Branche 6 - Rôle"])
async def b6_select_role(text: str, emotion_data: Dict[str, Any]):
    prompt_input = f"Requête : {text}\nAnalyse émotionnelle : {json.dumps(emotion_data, ensure_ascii=False)}"
    return await call_mistral(PROMPT_B6_ROLE, prompt_input)


@app.post("/api/v1/b7-unity/synthesize", tags=["Branche 7 - Unité"])
async def b7_synthesize_response(context: Dict[str, Any], correction_note: Optional[str] = None):
    user_payload = json.dumps(context, ensure_ascii=False)
    if correction_note:
        user_payload += f"\n\nATTENTION - CORRECTION DU CENTRE H EXIGÉE : {correction_note}"

    draft = await call_mistral(PROMPT_B7_UNITY, user_payload, model="mistral-large-latest", json_mode=False)
    return {"unified_draft": draft}


@app.post("/api/v1/centre-h/evaluate", tags=["Branche 8 - Centre H"])
async def b8_evaluate_homeostasis(original_query: str, draft: str, lessons: List[str]):
    eval_input = (
        f"Demande initiale : {original_query}\n"
        f"Leçons passées : {json.dumps(lessons, ensure_ascii=False)}\n"
        f"Réponse générée à évaluer : {draft}"
    )
    return await call_mistral(PROMPT_B8_CENTRE_H, eval_input)


async def consolidate_experience_bg(session_id: str, context: str, draft: str, score: float, lesson: str):
    """Tâche de fond asynchrone pour enregistrer l'expérience dans PostgreSQL."""
    if not db_pool:
        return
    record = ExperienceRecord(
        session_id=session_id,
        context=context[:300],
        action_summary=draft[:300],
        homeostasis_score=score,
        lesson_learned=lesson
    )
    await b4_store_memory(record)


# =====================================================================
# AUDIT & NETTOYAGE DE LA MÉMOIRE (BRANCHE 4)
# =====================================================================

@app.get("/api/v1/b4-time/audit", tags=["Branche 4 - Temps & Mémoire"])
async def b4_audit_memory(session_id: Optional[str] = None, limit: int = 20, offset: int = 0):
    """Consulte la mémoire expérientielle : statistiques globales et liste paginée des leçons apprises."""
    if not db_pool:
        raise HTTPException(status_code=500, detail="DATABASE_URL non configurée.")

    where_clause = "WHERE session_id = $1" if session_id else ""
    params: List[Any] = [session_id] if session_id else []

    async with db_pool.acquire() as conn:
        total = await conn.fetchval(
            f"SELECT COUNT(*) FROM code8_experiences {where_clause}",
            *params
        )
        stats = await conn.fetchrow(
            f"""
            SELECT COALESCE(AVG(homeostasis_score), 0) AS avg_score,
                   MIN(timestamp) AS oldest,
                   MAX(timestamp) AS newest
            FROM code8_experiences {where_clause}
            """,
            *params
        )
        rows = await conn.fetch(
            f"""
            SELECT id, timestamp, session_id, context, action_summary, homeostasis_score, lesson_learned
            FROM code8_experiences {where_clause}
            ORDER BY timestamp DESC
            LIMIT ${len(params) + 1} OFFSET ${len(params) + 2}
            """,
            *params, limit, offset
        )

    return {
        "total_experiences": total,
        "stats": {
            "average_homeostasis_score": round(float(stats["avg_score"]), 3),
            "oldest_experience": stats["oldest"].isoformat() if stats["oldest"] else None,
            "newest_experience": stats["newest"].isoformat() if stats["newest"] else None
        },
        "experiences": [
            {
                "id": r["id"],
                "timestamp": r["timestamp"].isoformat(),
                "session_id": r["session_id"],
                "context": r["context"],
                "action_summary": r["action_summary"],
                "homeostasis_score": r["homeostasis_score"],
                "lesson_learned": r["lesson_learned"]
            }
            for r in rows
        ],
        "pagination": {"limit": limit, "offset": offset}
    }


@app.delete("/api/v1/b4-time/audit", tags=["Branche 4 - Temps & Mémoire"])
async def b4_cleanup_memory(
    session_id: Optional[str] = None,
    min_score: Optional[float] = None,
    purge_all: bool = False,
    confirm: bool = False
):
    """Nettoie la mémoire expérientielle. Un seul critère à la fois : session_id, min_score (supprime les leçons de faible qualité) ou purge_all. confirm=true obligatoire."""
    if not db_pool:
        raise HTTPException(status_code=500, detail="DATABASE_URL non configurée.")

    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Nettoyage refusé : appelez à nouveau avec confirm=true."
        )

    criteria = [c for c in (session_id is not None, min_score is not None, purge_all) if c]
    if len(criteria) > 1:
        raise HTTPException(
            status_code=400,
            detail="Choisissez un seul critère de suppression : session_id, min_score ou purge_all."
        )
    if not criteria:
        raise HTTPException(
            status_code=400,
            detail="Aucun critère fourni : précisez session_id, min_score ou purge_all."
        )

    if purge_all:
        query, params = "DELETE FROM code8_experiences RETURNING id", []
    elif session_id is not None:
        query, params = "DELETE FROM code8_experiences WHERE session_id = $1 RETURNING id", [session_id]
    else:
        query, params = "DELETE FROM code8_experiences WHERE homeostasis_score < $1 RETURNING id", [min_score]

    async with db_pool.acquire() as conn:
        deleted = await conn.fetch(query, *params)

    return {
        "status": "purged" if purge_all else "cleaned",
        "deleted_count": len(deleted),
        "criteria": {
            "session_id": session_id,
            "min_score": min_score,
            "purge_all": purge_all
        }
    }


# =====================================================================
# ORCHESTRATEUR CENTRAL : LE CENTRE H
# =====================================================================

@app.post("/api/v1/centre-h/process", response_model=CentreHResponse, tags=["Branche 8 - Centre H"])
async def centre_h_orchestrator(request: UserRequest, background_tasks: BackgroundTasks):
    # 1. Branche 1 : Ingestion
    b1_res = await b1_ingest_data(request.input_text)
    cleaned_text = b1_res["cleaned_text"]

    # 2. Branches 2 & 4 en parallèle : Émotion + Recherche Vectorielle d'Expérience
    b2_res, b4_res = await asyncio.gather(
        b2_analyze_emotion(cleaned_text),
        b4_retrieve_memory(cleaned_text)
    )
    lessons = b4_res["retrieved_lessons"]

    # 3. Branches 3 & 6 en parallèle : Logique + Sélection du Rôle
    b3_res, b6_res = await asyncio.gather(
        b3_logical_reasoning(cleaned_text, lessons),
        b6_select_role(cleaned_text, b2_res)
    )

    # 4. Branche 7 : Unification
    synthesis_context = {
        "requete_utilisateur": cleaned_text,
        "branche_2_emotion": b2_res,
        "branche_3_logique": b3_res,
        "branche_4_memoire_lessons": lessons,
        "branche_6_role": b6_res
    }
    b7_res = await b7_synthesize_response(synthesis_context)
    draft = b7_res["unified_draft"]

    # 5. Branche 8 (Centre H) : Évaluation homéostatique
    eval_res = await b8_evaluate_homeostasis(cleaned_text, draft, lessons)
    score = eval_res.get("homeostasis_score", 0.8)

    # Boucle d'auto-correction si l'homéostasie est inférieure à 0.75
    if score < 0.75:
        b7_retry = await b7_synthesize_response(
            synthesis_context,
            correction_note=eval_res.get("imbalance_diagnosis", "Améliorer la cohérence globale.")
        )
        draft = b7_retry["unified_draft"]

    # 6. Branche 5 : Mise en forme
    b5_res = await b5_format_output(draft, request.expected_format)
    final_response = b5_res["formatted_content"]

    # 7. Sauvegarde vectorielle permanente en arrière-plan (Branche 4 + 8)
    background_tasks.add_task(
        consolidate_experience_bg,
        request.session_id,
        cleaned_text,
        final_response,
        score,
        eval_res.get("lesson_learned", "Interaction nominale.")
    )

    return CentreHResponse(
        response=final_response,
        telemetry_code_8={
            "b2_emotion_detected": b2_res.get("detected_tone"),
            "b3_logic_confidence": b3_res.get("confidence"),
            "b4_past_experiences_used": len(lessons),
            "b5_form_applied": request.expected_format,
            "b6_active_role": b6_res.get("active_role"),
            "b8_homeostasis_score": score,
            "b8_lesson_generated": eval_res.get("lesson_learned"),
            "permanent_memory_active": db_pool is not None
        }
    )
