-- Gold: weekly sales per SKU (only weeks with sales; valid sale lines only)
select
    stock_code,
    cast(date_trunc('week', invoiced_at) as date)   as week_start,
    sum(quantity)                                   as units,
    sum(quantity * unit_price)                      as revenue,
    count(distinct invoice_no)                      as n_invoices,
    count(distinct customer_id)                     as n_customers
from {{ ref('stg_retail_lines') }}
where is_valid_sale
group by 1, 2
