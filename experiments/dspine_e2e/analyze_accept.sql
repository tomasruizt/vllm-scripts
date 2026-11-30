-- Per-position acceptance from accept_per_pos.py rows. Run: duckdb -c ".read analyze_accept.sql" with RUN set below.
-- p_reach: P(draft at pos is accepted) = accepted / drafts. p_cond: P(accept pos | pos-1 accepted).
-- al_k: acceptance length if K were truncated to pos (exact for a draft that is causal within the block).
CREATE OR REPLACE TABLE acc AS
SELECT * FROM read_json_auto(getvariable('run') || '/accept-*.jsonl', filename = true);

CREATE OR REPLACE VIEW pos AS
WITH agg AS (
  SELECT 'k' || k || CASE WHEN thinking THEN '-think' ELSE '-nothink' END AS variant,
         coalesce(category, 'ALL') AS category, pos, sum(accepted) AS accepted, sum(drafts) AS drafts
  FROM acc GROUP BY GROUPING SETS ((variant, category, pos), (variant, pos))
)
SELECT *, accepted / drafts AS p_reach,
       accepted / lag(accepted, 1, drafts) OVER w AS p_cond,
       1 + sum(accepted) OVER w / drafts AS al_k
FROM agg WINDOW w AS (PARTITION BY variant, category ORDER BY pos);
