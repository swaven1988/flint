---
policy_id: POL-PII-001
title: Mask PII columns before writing to curated or gold layers
category: pii
severity: BLOCK
---
All columns classified as PII (such as email, phone, full_name, ssn, or address) must be
hashed with SHA-256 (`F.sha2(F.col(col_name), 256)`) or masked before writing to curated
or gold tables. Never write raw unmasked PII columns into downstream analytics datasets.
