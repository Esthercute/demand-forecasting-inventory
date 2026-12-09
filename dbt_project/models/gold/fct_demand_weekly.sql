-- Gold: DENSE weekly demand series. Each SKU has one row for every week between
-- its first and last sale; weeks without sales are filled with 0 (needed for forecasting).
with bounds as (
    select min(week_start) as mn, max(week_start) as mx
    from {{ ref('fct_sales_weekly') }}
),

weeks as (
    select cast(w as date) as week_start
    from (
        select unnest(generate_series(cast(mn as timestamp), cast(mx as timestamp), interval 7 day)) as w
        from bounds
    )
)

select
    r.stock_code,
    w.week_start,
    coalesce(s.units, 0)        as units,
    coalesce(s.revenue, 0.0)    as revenue,
    coalesce(s.n_invoices, 0)   as n_invoices
from {{ ref('dim_sku_range') }} r
join weeks w
  on w.week_start between r.first_week and r.last_week
left join {{ ref('fct_sales_weekly') }} s
  on s.stock_code = r.stock_code and s.week_start = w.week_start
