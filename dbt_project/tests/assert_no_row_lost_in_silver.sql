-- Reconciliation: silver must contain exactly the rows that bronze holds
with b as (select count(*) as n from read_parquet('data/bronze/retail__*.parquet', union_by_name = true)),
     s as (select count(*) as n from {{ ref('stg_retail_lines') }})
select b.n as bronze_rows, s.n as silver_rows
from b, s
where b.n != s.n
