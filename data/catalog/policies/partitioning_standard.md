---
policy_id: POL-PART-001
title: Partition large fact and event tables by date column
category: partitioning
severity: WARN
---
Fact and event tables written to Parquet, Delta, or Iceberg in curated and gold layers
should be partitioned by a low-cardinality date column (such as `order_date` or `event_date`)
to prevent full-table scans and keep partition file sizes balanced.
