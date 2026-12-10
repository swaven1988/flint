CREATE TABLE IF NOT EXISTS sales.customers (
    customer_id BIGINT NOT NULL COMMENT 'Unique customer identifier',
    full_name STRING NOT NULL COMMENT 'Customer full name (PII)',
    email STRING COMMENT 'Customer email address (PII)',
    phone STRING COMMENT 'Customer phone number (PII)',
    country STRING COMMENT 'ISO country code',
    signup_date DATE COMMENT 'Customer registration date'
)
COMMENT 'Customer master dimension table containing PII attributes';
