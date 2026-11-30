-- suite_job.sh results: fastest of the passes per case and impl, new vs. head and main.
-- Usage, in a fetched run folder: cd results/topk-suite/RUN && duckdb < ../../../suite_summary.sql
create or replace table raw as
unpivot (select regexp_extract(filename, '/(report|glm)_r', 1) suite, Scenario s, Batch b, Vocab v,
                columns('.*\(ms\)|.*check')
         from read_json('results/*_r*.jsonl', filename = true))
on columns('.*\(ms\)') into name impl value ms;
create or replace table m as
select suite, s, b, v, replace(impl, ' (ms)', '') impl, min(ms) * 1000 us from raw group by all;
create or replace table w as pivot m on impl using first(us) group by suite, s, b, v;
copy w to 'suite.parquet';
select suite, count(*) n,
       round(100 * (exp(avg(ln(new / head))) - 1), 1) new_vs_head_pct,
       round(100 * (exp(avg(ln(new / triton))) - 1), 1) new_vs_main_pct,
       round(100 * (exp(avg(ln(head / triton))) - 1), 1) head_vs_main_pct,
       sum((new >= 0.9 * triton)::int) new_not_10pct_faster, sum((head >= 0.9 * triton)::int) head_not_10pct_faster,
       round(max(100 * (new / head - 1)), 1) worst_vs_head_pct
from w group by suite;
select 'inexact' what, count(*) from read_json('results/*_r*.jsonl') where not ("new check" and "head check");
select s, round(100 * (exp(avg(ln(new / head))) - 1), 1) new_vs_head_pct from w group by s order by 2 desc;
pivot (select "case" c, impl, round(us) us from read_json('results/robust.jsonl')) on impl using first(us) order by c;
select impl, sum(rows_mismatched) mismatched_rows from read_json('results/robust.jsonl') group by 1;
