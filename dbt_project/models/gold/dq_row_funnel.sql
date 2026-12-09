-- Gold: where did every ingested row go? The categories are mutually exclusive
-- and add up to rows_ingested, so no row is unaccounted for.
select
    count(*)                                                                  as rows_ingested,
    count(*) filter (where is_duplicate)                                      as duplicate_rows,
    count(*) filter (where not is_duplicate and is_cancellation)              as cancellation_rows,
    count(*) filter (where not is_duplicate and not is_cancellation
                           and not is_product)                                as non_product_rows,
    count(*) filter (where not is_duplicate and not is_cancellation
                           and is_product and not is_valid_sale)              as other_invalid_rows,
    count(*) filter (where is_valid_sale)                                     as valid_sale_rows,
    count(*) filter (where is_valid_sale and customer_id is null)             as valid_sale_rows_without_customer
from {{ ref('stg_retail_lines') }}
