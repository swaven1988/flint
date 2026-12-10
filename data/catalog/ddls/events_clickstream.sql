CREATE TABLE IF NOT EXISTS events.clickstream (
    event_id STRING NOT NULL COMMENT 'Unique event UUID',
    user_id BIGINT COMMENT 'Authenticated user identifier',
    event_type STRING NOT NULL COMMENT 'Event action (page_view, add_to_cart, checkout)',
    page_url STRING COMMENT 'Visited page URL',
    event_ts TIMESTAMP NOT NULL COMMENT 'Event UTC timestamp'
)
COMMENT 'Web and mobile clickstream event log'
PARTITIONED BY (event_date DATE);
