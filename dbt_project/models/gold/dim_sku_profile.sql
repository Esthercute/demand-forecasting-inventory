-- Gold: ABC / XYZ classification, demand pattern and forecasting scope per SKU
--   ABC: share of revenue made by the SKUs ranked above (A while that is < 80%, B < 95%, else C)
--   XYZ: coefficient of variation of weekly demand (X < 0.5, Y < 1.0, Z >= 1.0)
--   Pattern (Syntetos-Boylan): ADI = avg weeks between sales, CV2 = variability of non-zero demand
with series as (
    select
        stock_code,
        count(*)                                  as weeks_in_range,
        count(*) filter (where units > 0)         as active_weeks,
        avg(units)                                as mean_units,
        stddev_pop(units)                         as sd_units
    from {{ ref('fct_demand_weekly') }}
    group by stock_code
),

nz as (
    select stock_code, avg(units) as mean_nz, stddev_pop(units) as sd_nz
    from {{ ref('fct_demand_weekly') }}
    where units > 0
    group by stock_code
),

joined as (
    select
        r.stock_code,
        r.description,
        r.first_week,
        r.last_week,
        r.total_units,
        r.total_revenue,
        s.weeks_in_range,
        s.active_weeks,
        s.mean_units,
        s.sd_units,
        s.weeks_in_range * 1.0 / s.active_weeks                               as adi,
        pow(nz.sd_nz / nz.mean_nz, 2)                                         as cv2,
        s.sd_units / nullif(s.mean_units, 0)                                  as cv,
        (sum(r.total_revenue) over (order by r.total_revenue desc, r.stock_code
                                    rows between unbounded preceding and current row)
            - r.total_revenue) / sum(r.total_revenue) over ()                 as revenue_share_before,
        r.last_week >= (select max(week_start) from {{ ref('fct_sales_weekly') }}) - interval 56 day
                                                                              as is_recently_active
    from {{ ref('dim_sku_range') }} r
    join series s using (stock_code)
    join nz using (stock_code)
),

classified as (
    select
        *,
        case when revenue_share_before < 0.80 then 'A'
             when revenue_share_before < 0.95 then 'B'
             else 'C' end                                                     as abc_class,
        case when cv < 0.5 then 'X'
             when cv < 1.0 then 'Y'
             else 'Z' end                                                     as xyz_class,
        case when adi <  1.32 and cv2 <  0.49 then 'smooth'
             when adi >= 1.32 and cv2 <  0.49 then 'intermittent'
             when adi <  1.32 and cv2 >= 0.49 then 'erratic'
             else 'lumpy' end                                                 as demand_pattern,
        (is_recently_active and active_weeks >= 40)                           as is_eligible
    from joined
),

ranked as (
    select
        *,
        case when is_eligible
             then row_number() over (partition by is_eligible order by total_revenue desc)
        end                                                                   as scope_rank
    from classified
)

select
    *,
    coalesce(scope_rank <= {{ var('scope_skus', 300) }}, false)               as in_scope
from ranked
