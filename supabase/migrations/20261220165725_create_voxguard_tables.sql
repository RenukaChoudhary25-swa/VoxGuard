/*
# Create VoxGuard analysis history and model registry tables

1. New Tables
- `analyses`: one row per audio file analyzed. Stores the file name, duration,
  final verdict (genuine / spoof / inconclusive), the fake-likelihood percentage,
  and the full structured forensic result (layer scores, indicators, segment
  findings) as JSON so the dashboard and history views can re-render it.
- `model_registry`: persists the trained detector weights and evaluation metrics
  so a trained model survives page reloads and can be reloaded later.

2. Columns (analyses)
- `id` (uuid, primary key)
- `file_name` (text, not null)
- `duration_seconds` (real, not null)
- `verdict` (text, not null) — 'genuine' | 'spoof' | 'inconclusive'
- `fake_percent` (real, not null)
- `result` (jsonb, not null) — full forensic report payload
- `created_at` (timestamptz, default now())

3. Columns (model_registry)
- `id` (text, primary key) — stable key, e.g. 'voxguard-aasist-lite'
- `weights` (jsonb, not null) — trained layer weights
- `metrics` (jsonb, not null) — training/eval metrics
- `trained_at` (timestamptz, default now())

4. Security
- Enable RLS on both tables.
- This app has no sign-in screen, so policies target `anon, authenticated`
  and the data is intentionally shared (single-tenant forensic workspace).
- Grant SELECT/INSERT/DELETE to anon + authenticated for `analyses`;
  SELECT/INSERT/UPDATE/DELETE for `model_registry` (weights are upserted).
*/

CREATE TABLE IF NOT EXISTS analyses (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  file_name text NOT NULL,
  duration_seconds real NOT NULL,
  verdict text NOT NULL,
  fake_percent real NOT NULL,
  result jsonb NOT NULL,
  created_at timestamptz DEFAULT now()
);

CREATE TABLE IF NOT EXISTS model_registry (
  id text PRIMARY KEY,
  weights jsonb NOT NULL,
  metrics jsonb NOT NULL,
  trained_at timestamptz DEFAULT now()
);

ALTER TABLE analyses ENABLE ROW LEVEL SECURITY;
ALTER TABLE model_registry ENABLE ROW LEVEL SECURITY;

GRANT SELECT, INSERT, DELETE ON analyses TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON model_registry TO anon, authenticated;

DROP POLICY IF EXISTS "analyses_select" ON analyses;
CREATE POLICY "analyses_select" ON analyses
FOR SELECT TO anon, authenticated USING (true);

DROP POLICY IF EXISTS "analyses_insert" ON analyses;
CREATE POLICY "analyses_insert" ON analyses
FOR INSERT TO anon, authenticated WITH CHECK (true);

DROP POLICY IF EXISTS "analyses_delete" ON analyses;
CREATE POLICY "analyses_delete" ON analyses
FOR DELETE TO anon, authenticated USING (true);

DROP POLICY IF EXISTS "model_registry_select" ON model_registry;
CREATE POLICY "model_registry_select" ON model_registry
FOR SELECT TO anon, authenticated USING (true);

DROP POLICY IF EXISTS "model_registry_insert" ON model_registry;
CREATE POLICY "model_registry_insert" ON model_registry
FOR INSERT TO anon, authenticated WITH CHECK (true);

DROP POLICY IF EXISTS "model_registry_update" ON model_registry;
CREATE POLICY "model_registry_update" ON model_registry
FOR UPDATE TO anon, authenticated USING (true) WITH CHECK (true);

DROP POLICY IF EXISTS "model_registry_delete" ON model_registry;
CREATE POLICY "model_registry_delete" ON model_registry
FOR DELETE TO anon, authenticated USING (true);
