-- Every ingested row must fall in exactly one funnel category
select *
from {{ ref('dq_row_funnel') }}
where rows_ingested != duplicate_rows + cancellation_rows + non_product_rows
                       + other_invalid_rows + valid_sale_rows
