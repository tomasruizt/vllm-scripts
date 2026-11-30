-- Per-position acceptance under adaptive verification, pooled over verify steps, from the
-- per-step accepted/verified arrays (per_request_spec_decode_metrics=detailed).
-- Usage: duckdb -cmd "SET VARIABLE av = '<av requests.jsonl>'; SET VARIABLE off = '<AV-off requests.jsonl>'" -f analyze_av.sql
--   verified:   P(position i verified)
--   acc:        P(position i accepted), over all steps (what the vLLM log reports)
--   acc_if_ver: P(accepted | verified and position i-1 accepted), the chain-conditional rate
--   off_cond:   the same chain-conditional rate with AV off (every position verified)
SET lambda_syntax = 'ENABLE_SINGLE_ARROW';

CREATE OR REPLACE TABLE steps AS
SELECT unnest(per_step_accepted) AS a, unnest(per_step_verified) AS v
FROM read_json_auto(getvariable('av'));

CREATE OR REPLACE TABLE av AS
SELECT i AS pos,
       avg((v >= i)::INT) AS verified,
       avg((a >= i)::INT) AS acc,
       sum((a >= i)::INT) / sum((v >= i AND a >= i - 1)::INT) AS acc_if_ver
FROM steps, range(1, 16) t(i) GROUP BY i;

CREATE OR REPLACE TABLE off AS
WITH h AS (SELECT histogram FROM read_json_auto(getvariable('off'))),
reach AS (SELECT i, sum(list_sum(histogram[i + 1:])) AS r FROM h, range(0, 16) t(i) GROUP BY i)
SELECT i AS pos, r / lag(r) OVER (ORDER BY i) AS off_cond, r / max(r) OVER () AS off_acc FROM reach;

SELECT pos, round(verified, 3) verified, round(acc, 3) acc, round(acc_if_ver, 3) acc_if_ver,
       round(off_cond, 3) off_cond, round(off_acc, 3) off_acc
FROM av JOIN off USING (pos) ORDER BY pos;
