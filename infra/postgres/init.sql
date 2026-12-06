-- Enable pgvector for HNSW dense similarity search and pg_trgm for lexical fuzzy matching.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
