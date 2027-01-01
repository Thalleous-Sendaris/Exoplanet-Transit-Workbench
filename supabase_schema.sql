-- Result cache used by supabase_store.py. Run once in the Supabase SQL editor.
create table if not exists public.vetting_runs (
  id                  bigint generated always as identity primary key,
  cache_key           text not null unique,
  target              text not null,
  period_min          double precision,
  period_max          double precision,
  include_tpf         boolean,
  sector_label        text,
  vetting_score       integer,
  vetting_disposition text,
  payload             jsonb not null,
  created_at          timestamptz not null default now()
);
-- No policies: only the server's service key can read or write.
alter table public.vetting_runs enable row level security;
