-- The whole database. `make tables` runs this file.
-- IF NOT EXISTS: running it again changes nothing.

CREATE EXTENSION IF NOT EXISTS vector SCHEMA public;   -- embeddings
CREATE EXTENSION IF NOT EXISTS pg_search;              -- BM25 keyword search
CREATE EXTENSION IF NOT EXISTS pg_trgm SCHEMA public;  -- search inside author names


-- One row per paper.
CREATE TABLE IF NOT EXISTS papers (
    id         TEXT PRIMARY KEY,  -- arXiv id, e.g. '2310.06825'
    title      TEXT NOT NULL,
    abstract   TEXT NOT NULL,
    published  DATE,              -- first version on arXiv
    venue      TEXT,              -- e.g. 'ICLR'; NULL = not published, or unknown
    venue_year SMALLINT
);

CREATE INDEX IF NOT EXISTS papers_venue_idx ON papers (venue) WHERE venue IS NOT NULL;

-- BM25. stemmer: "networks" also finds "network". stopwords: skip "the", "of"...
CREATE INDEX IF NOT EXISTS papers_bm25_idx ON papers USING paradedb (
    id,
    (title::pdb.simple('stemmer=english', 'stopwords_language=english')),
    (abstract::pdb.simple('stemmer=english', 'stopwords_language=english'))
);


-- A paper has several authors: one row for each.
CREATE TABLE IF NOT EXISTS paper_authors (
    paper_id TEXT NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
    position SMALLINT NOT NULL,         -- 0 = first author
    name     TEXT NOT NULL,
    PRIMARY KEY (paper_id, position)
);

-- Makes LIKE '%lecun%' fast, by indexing every group of 3 letters.
CREATE INDEX IF NOT EXISTS paper_authors_name_trgm_idx
    ON paper_authors USING GIN (lower(name) public.gin_trgm_ops);


-- One vector per paper. `make embed` fills it, then builds its HNSW index:
-- indexing once at the end is much faster than after every insert.
CREATE TABLE IF NOT EXISTS paper_embeddings_qwen3_0_6b (
    paper_id  TEXT PRIMARY KEY REFERENCES papers (id) ON DELETE CASCADE,
    embedding VECTOR(1024) NOT NULL
);


-- Benchmark questions, and the papers that answer them.
CREATE TABLE IF NOT EXISTS eval_queries (
    qid   TEXT PRIMARY KEY,
    text  TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('dev', 'test'))
);

CREATE TABLE IF NOT EXISTS eval_qrels (
    qid      TEXT NOT NULL REFERENCES eval_queries (qid) ON DELETE CASCADE,
    paper_id TEXT NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
    PRIMARY KEY (qid, paper_id)
);
