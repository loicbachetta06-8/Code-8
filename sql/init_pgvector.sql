-- 1. Activer l'extension vectorielle
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Créer la table de mémoire expérientielle (Branche 4)
CREATE TABLE IF NOT EXISTS code8_experiences (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    session_id VARCHAR(100),
    context TEXT NOT NULL,
    action_summary TEXT,
    homeostasis_score FLOAT,
    lesson_learned TEXT NOT NULL,
    embedding vector(1024)
);

-- 3. Créer un index pour accélérer la recherche de similarité cosinus
CREATE INDEX IF NOT EXISTS idx_code8_embedding
ON code8_experiences USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);
