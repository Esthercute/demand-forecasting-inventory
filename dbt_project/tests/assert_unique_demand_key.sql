select stock_code, week_start, count(*) as n
from {{ ref('fct_demand_weekly') }}
group by 1, 2
having count(*) > 1
