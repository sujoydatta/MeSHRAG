CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS mesh_terms (
  id SERIAL PRIMARY KEY,
  preferred_term TEXT UNIQUE NOT NULL,
  scope_note TEXT NOT NULL,
  search_text TEXT NOT NULL,
  search_tsv TSVECTOR,
  embedding VECTOR(768)
);

CREATE INDEX IF NOT EXISTS mesh_terms_search_tsv_gin
  ON mesh_terms USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS mesh_terms_embedding_hnsw
  ON mesh_terms USING hnsw (embedding vector_cosine_ops);

CREATE OR REPLACE FUNCTION mesh_terms_tsv_trigger()
RETURNS trigger AS $$
begin
  new.search_tsv :=
    setweight(to_tsvector('english', coalesce(new.preferred_term, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(new.scope_note, '')), 'B') ||
    setweight(to_tsvector('english', coalesce(new.search_text, '')), 'C');
  return new;
end
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS tsv_update ON mesh_terms;

CREATE TRIGGER tsv_update
BEFORE INSERT OR UPDATE ON mesh_terms
FOR EACH ROW
EXECUTE FUNCTION mesh_terms_tsv_trigger();
