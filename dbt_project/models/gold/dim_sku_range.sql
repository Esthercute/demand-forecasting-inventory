-- Gold: life span and totals of each SKU
with w as (
    select
        stock_code,
        min(week_start)   as first_week,
        max(week_start)   as last_week,
        count(*)          as sales_weeks,
        sum(units)        as total_units,
        sum(revenue)      as total_revenue
    from {{ ref('fct_sales_weekly') }}
    group by stock_code
),

d as (
    select stock_code, arg_max(description, invoiced_at) as description
    from {{ ref('stg_retail_lines') }}
    where is_valid_sale
    group by stock_code
)

select w.*, d.description
from w
left join d using (stock_code)
