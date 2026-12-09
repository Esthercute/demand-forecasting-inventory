select stock_code, week_start, units
from {{ ref('fct_demand_weekly') }}
where units < 0
