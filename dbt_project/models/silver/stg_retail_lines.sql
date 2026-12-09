-- Silver: ALL bronze rows, typed and FLAGGED (nothing is removed here).
-- Whether a row is used for demand is decided by the flags, so every
-- exclusion is visible and countable (see dq_row_funnel).
with src as (
    select
        cast("Invoice" as varchar)                                             as invoice_no,
        trim("StockCode")                                                      as stock_code,
        trim("Description")                                                    as description,
        try_cast(try_cast("Quantity" as double) as integer)                    as quantity,
        coalesce(
            try_cast("InvoiceDate" as timestamp),
            try_strptime("InvoiceDate", '%m/%d/%Y %H:%M')
        )                                                                      as invoiced_at,
        try_cast("Price" as double)                                            as unit_price,
        try_cast(try_cast("Customer ID" as double) as bigint)                  as customer_id,
        trim("Country")                                                        as country,
        _source_file,
        _source_sheet,
        _source_row,
        _ingested_at
    from read_parquet('data/bronze/retail__*.parquet', union_by_name = true)
),

flagged as (
    select
        *,
        coalesce(upper(invoice_no) like 'C%', false)                           as is_cancellation,
        coalesce(regexp_matches(stock_code, '^[0-9]{5}'), false)               as is_product,
        row_number() over (
            partition by invoice_no, stock_code, description, quantity,
                         invoiced_at, unit_price, customer_id, country
            order by _source_file, _source_sheet, _source_row
        )                                                                      as dup_rank
    from src
)

select
    *,
    dup_rank > 1                                                               as is_duplicate,
    coalesce(
        not is_cancellation and is_product and dup_rank = 1
        and quantity > 0 and unit_price > 0 and invoiced_at is not null,
        false
    )                                                                          as is_valid_sale
from flagged
