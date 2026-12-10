CREATE TABLE IF NOT EXISTS sales.orders (
    order_id BIGINT NOT NULL COMMENT 'Primary order identifier',
    customer_id BIGINT NOT NULL COMMENT 'Foreign key to sales.customers',
    amount DECIMAL(12, 2) NOT NULL COMMENT 'Order total amount in USD',
    status STRING NOT NULL COMMENT 'Order status (ACTIVE, CANCELLED, REFUNDED)',
    region STRING COMMENT 'Sales region code',
    created_at TIMESTAMP NOT NULL COMMENT 'Order creation timestamp'
)
COMMENT 'Raw and curated customer order transactions'
PARTITIONED BY (order_date DATE);
