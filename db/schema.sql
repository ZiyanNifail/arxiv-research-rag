-- PaperPilot database objects. Safe to run more than once.
-- Tables sit in schema "rag", which the Supabase REST API does not expose. The Worker reads through the
-- functions at the bottom with a publishable key; it cannot write, or read the tables directly.
create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create schema if not exists rag;

do $$ begin create role rag_ingest nologin; exception when duplicate_object then null; end $$;
grant usage on schema rag, extensions to rag_ingest;

create table if not exists rag.arxiv_papers (
  id text primary key,
  doc_id text not null,
  content text not null,
  metadata jsonb not null default '{}'::jsonb,
  content_hash text not null,
  -- Half precision: 2 bytes a dimension. No HNSW index: at this size an exact search is fast, never
  -- misses rows when filters are used, and needs no index memory.
  embedding extensions.halfvec(1024) not null,
  updated_at timestamptz not null default now()
);
create index if not exists arxiv_papers_doc_idx on rag.arxiv_papers (doc_id);

alter table rag.arxiv_papers enable row level security;
drop policy if exists ingest_all on rag.arxiv_papers;
create policy ingest_all on rag.arxiv_papers to rag_ingest using (true) with check (true);
grant select, insert, update, delete on rag.arxiv_papers to rag_ingest;

-- Takes the question and its rewrites as a JSON array of vectors in text form. Finds the papers nearest to
-- each, then picks a varied list by maximal marginal relevance: every pick is scored
--   0.7 * similarity to the best matching query - 0.3 * similarity to the closest paper already picked
create or replace function public.arxiv_papers_search(
  query_embeddings jsonb, match_count int default 8, min_score double precision default 0, filter jsonb default '{}'::jsonb)
returns table (id text, content text, metadata jsonb, score double precision)
language plpgsql stable security definer set search_path = rag, extensions, pg_temp as $$
declare
  per_query constant int := 40 / greatest(least(jsonb_array_length(query_embeddings), 4), 1);
  ids text[]; scores double precision[]; vectors halfvec[]; overlap double precision[];
  picked int[] := '{}'; best int;
begin
  with queries as (
    select value::halfvec(1024) as v from jsonb_array_elements_text(query_embeddings) limit 4
  ), near as (
    select n.id, n.embedding, 1 - n.distance as score from queries q cross join lateral (
      select p.id, p.embedding, p.embedding <=> q.v as distance
      from rag.arxiv_papers p
      where (filter->>'category' is null or p.metadata->'categories' ? (filter->>'category'))
        and (filter->>'year' is null or p.metadata->>'year' = filter->>'year')
      order by distance limit per_query) n
  ), candidates as (
    select distinct on (n.id) n.* from near n where n.score >= min_score order by n.id, n.score desc
  )
  select array_agg(c.id order by c.score desc, c.id), array_agg(c.score order by c.score desc, c.id),
         array_agg(c.embedding order by c.score desc, c.id), array_agg(0.0)
  into ids, scores, vectors, overlap from candidates c;

  for step in 1..least(match_count, 20, coalesce(cardinality(ids), 0)) loop
    select i into best from generate_subscripts(ids, 1) i where i <> all(picked)
    order by 0.7 * scores[i] - 0.3 * overlap[i] desc, i limit 1;
    picked := picked || best;
    return query select p.id, p.content, p.metadata, scores[best] from rag.arxiv_papers p where p.id = ids[best];
    select array_agg(greatest(overlap[i], 1 - (vectors[i] <=> vectors[best])) order by i)
    into overlap from generate_subscripts(ids, 1) i;
  end loop;
end $$;

create or replace function public.arxiv_papers_facets()
returns jsonb language sql stable security definer set search_path = rag, pg_temp as $$
  select jsonb_build_object(
    -- Papers are cross-listed to many fields. The 15 most common ones keep the list readable.
    'category', (select coalesce(jsonb_agg(name order by papers desc, name), '[]') from (
      select name, count(*) as papers from rag.arxiv_papers, jsonb_array_elements_text(metadata->'categories') as name
      group by name order by papers desc, name limit 15) common),
    'year', (select coalesce(jsonb_agg(year order by year desc), '[]') from (
      select distinct metadata->>'year' as year from rag.arxiv_papers where metadata ? 'year') years))
$$;

create or replace function public.arxiv_papers_stats()
returns jsonb language sql stable security definer set search_path = rag, pg_temp as $$
  select jsonb_build_object('chunks', count(*), 'documents', count(distinct doc_id), 'updated_at', max(updated_at))
  from rag.arxiv_papers
$$;

do $$ declare f text; begin
  foreach f in array array['arxiv_papers_search(jsonb, int, double precision, jsonb)', 'arxiv_papers_facets()', 'arxiv_papers_stats()'] loop
    execute format('revoke all on function public.%s from public', f);
    execute format('grant execute on function public.%s to anon, authenticated, service_role', f);
  end loop;
end $$;

-- How many questions were asked today. This part is identical in all five RAG repos, which can share a database.
-- The Worker counts a question before it is answered. A day runs from midnight to midnight UTC, like the free
-- allowance of Workers AI. `visitor` is a keyed hash that changes every day, never an address; '' is the whole site.
create table if not exists rag.questions_asked (
  site text not null,
  day date not null,
  visitor text not null,
  asked int not null,
  primary key (site, day, visitor)
);
alter table rag.questions_asked enable row level security;

-- Counts one question and returns 'ok', or returns which limit is used up: 'visitor' or 'site'.
create or replace function public.rag_count_question(site text, visitor text, visitor_limit int, site_limit int)
returns text language plpgsql security definer set search_path = rag, pg_temp as $$
#variable_conflict use_column
declare
  today constant date := (now() at time zone 'utc')::date;
  total int;
begin
  if coalesce($1, '') = '' or coalesce($2, '') = '' then raise exception 'site and visitor are required'; end if;
  -- One statement each, so that questions sent at the same moment cannot slip past a limit together.
  insert into questions_asked as q values ($1, today, $2, 1)
    on conflict (site, day, visitor) do update set asked = q.asked + 1 where q.asked < $3;
  if not found then return 'visitor'; end if;
  insert into questions_asked as q values ($1, today, '', 1)
    on conflict (site, day, visitor) do update set asked = q.asked + 1 where q.asked < $4
    returning q.asked into total;
  if not found then return 'site'; end if;
  if total = 1 then delete from questions_asked q where q.site = $1 and q.day < today; end if;
  return 'ok';
end $$;
revoke all on function public.rag_count_question(text, text, int, int) from public;
grant execute on function public.rag_count_question(text, text, int, int) to anon, authenticated, service_role;
