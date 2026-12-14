from __future__ import annotations

import pytest

from flint.schemas import (
    DataEndpoint,
    KeyValueOption,
    PipelineSpec,
    TargetEndpoint,
    TransformationStep,
)
from flint.template_engine import (
    list_presets,
    match_preset,
    render_if_matched,
    render_preset,
)
from flint.validators import validate_code


def _csv_dedup_spec(*, with_pii: bool = True, with_partitions: bool = True) -> PipelineSpec:
    steps = [
        TransformationStep(
            operation="deduplicate",
            inputs=["raw_orders"],
            output="dedup_orders",
            columns=["order_id"],
        )
    ]
    if with_pii:
        steps.append(
            TransformationStep(
                operation="mask_pii",
                inputs=["dedup_orders"],
                output="masked_orders",
                columns=["customer_email"],
            )
        )
    final_input = "masked_orders" if with_pii else "dedup_orders"
    return PipelineSpec(
        job_name="orders_csv_to_parquet",
        description="Read orders CSV, deduplicate on order_id, mask PII, write Parquet.",
        language="pyspark",
        platform="local",
        sources=[
            DataEndpoint(
                name="raw_orders",
                format="csv",
                location="data/raw/orders.csv",
                options=[KeyValueOption(key="header", value="true")],
            )
        ],
        targets=[
            TargetEndpoint(
                name="curated_orders",
                input=final_input,
                format="parquet",
                location="data/curated/orders",
                write_mode="overwrite",
                partition_by=["order_date"] if with_partitions else [],
            )
        ],
        transformations=steps,
        pii_columns=["customer_phone"] if with_pii else [],
    )


def _partitioned_append_spec(*, table_mode: bool = False) -> PipelineSpec:
    return PipelineSpec(
        job_name="events_partitioned_append",
        description="Filter valid clickstream events and append partitioned by event_date.",
        language="pyspark",
        platform="yarn",
        sources=[
            DataEndpoint(
                name="raw_events",
                format="table" if table_mode else "json",
                location="events.clickstream" if table_mode else "s3://bucket/raw/events/",
            )
        ],
        targets=[
            TargetEndpoint(
                name="curated_events",
                input="filtered_events",
                format="table" if table_mode else "parquet",
                location="analytics.clickstream_daily"
                if table_mode
                else "s3://bucket/curated/events/",
                write_mode="append",
                partition_by=["event_date", "country"],
            )
        ],
        transformations=[
            TransformationStep(
                operation="filter",
                inputs=["raw_events"],
                output="filtered_events",
                expression="event_id IS NOT NULL",
            )
        ],
    )


def test_list_presets_contains_expected_templates() -> None:
    presets = list_presets()
    assert presets == [
        "csv_to_parquet_dedup",
        "partitioned_append",
        "airflow_spark_submit_dag",
    ]


def test_csv_to_parquet_dedup_matches_and_passes_validator() -> None:
    spec = _csv_dedup_spec(with_pii=True, with_partitions=True)
    match = render_if_matched(spec, artifact_type="pyspark")

    assert match is not None
    assert match.preset_name == "csv_to_parquet_dedup"
    assert match.artifact_type == "pyspark"

    report = validate_code(match.code)
    assert report.passed is True, report.errors
    assert report.syntax_valid is True
    assert "dropDuplicates(['order_id'])" in match.code
    assert "F.sha2(F.col('customer_email')" in match.code
    assert "F.sha2(F.col('customer_phone')" in match.code
    assert "partitionBy('order_date')" in match.code
    assert "reader.option('header', 'true')" in match.code
    assert "reader.option('inferSchema', 'true')" in match.code
    assert "spark.stop()" in match.code


def test_simple_csv_to_parquet_without_transforms_matches_and_passes_validator() -> None:
    spec = PipelineSpec(
        job_name="simple_csv_copy",
        description="Convert raw CSV files to Parquet with no transformations.",
        sources=[DataEndpoint(name="raw_data", format="csv", location="data/raw.csv")],
        targets=[
            TargetEndpoint(
                name="out_data",
                input="raw_data",
                format="parquet",
                location="data/out",
            )
        ],
    )
    match = render_if_matched(spec, artifact_type="pyspark")
    assert match is not None
    assert match.preset_name == "csv_to_parquet_dedup"
    assert "dropDuplicates" not in match.code
    assert validate_code(match.code).passed is True


def test_partitioned_append_file_and_table_modes_pass_validator() -> None:
    file_spec = _partitioned_append_spec(table_mode=False)
    file_match = render_if_matched(file_spec, artifact_type="pyspark")
    assert file_match is not None
    assert file_match.preset_name == "partitioned_append"
    assert validate_code(file_match.code).passed is True
    assert "result = result.filter('event_id IS NOT NULL')" in file_match.code
    assert "writer.partitionBy('event_date', 'country')" in file_match.code
    assert "writer.save('s3://bucket/curated/events/')" in file_match.code

    table_spec = _partitioned_append_spec(table_mode=True)
    table_match = render_if_matched(table_spec, artifact_type="pyspark")
    assert table_match is not None
    assert table_match.preset_name == "partitioned_append"
    assert validate_code(table_match.code).passed is True
    assert "spark.table('events.clickstream')" in table_match.code
    assert "writer.saveAsTable('analytics.clickstream_daily')" in table_match.code


def test_airflow_spark_submit_dag_matches_and_passes_validator() -> None:
    spec = _partitioned_append_spec(table_mode=True)
    match = render_if_matched(
        spec,
        artifact_type="airflow_dag",
        schedule="0 2 * * *",
        application_path="hdfs:///apps/flint/events_partitioned_append.py",
    )
    assert match is not None
    assert match.preset_name == "airflow_spark_submit_dag"
    assert match.artifact_type == "airflow_dag"

    report = validate_code(match.code)
    assert report.passed is True, report.errors
    assert "from airflow import DAG" in match.code
    assert "SparkSubmitOperator" in match.code
    assert "dag_id='flint_events_partitioned_append'" in match.code
    assert "conn_id='spark_yarn'" in match.code
    assert "schedule='0 2 * * *'" in match.code
    assert "'spark.submit.deployMode': 'cluster'" in match.code
    assert "application='hdfs:///apps/flint/events_partitioned_append.py'" in match.code


def test_complex_specs_and_sql_fall_back_to_llm() -> None:
    multi_source_spec = PipelineSpec(
        job_name="orders_join_customers",
        description="Join orders and customers tables on customer_id.",
        sources=[
            DataEndpoint(name="orders", format="table", location="sales.orders"),
            DataEndpoint(name="customers", format="table", location="sales.customers"),
        ],
        targets=[
            TargetEndpoint(
                name="enriched_orders",
                input="joined_orders",
                format="parquet",
                location="data/curated/enriched_orders",
            )
        ],
        transformations=[
            TransformationStep(
                operation="join",
                inputs=["orders", "customers"],
                output="joined_orders",
                columns=["customer_id"],
            )
        ],
    )
    assert match_preset(multi_source_spec, artifact_type="pyspark") is None
    assert render_if_matched(multi_source_spec, artifact_type="pyspark") is None
    assert match_preset(multi_source_spec, artifact_type="sql") is None
    # Airflow DAG template still applies to any valid PipelineSpec
    dag_match = render_if_matched(multi_source_spec, artifact_type="airflow_dag")
    assert dag_match is not None
    assert validate_code(dag_match.code).passed is True


def test_filter_without_expression_does_not_match_partitioned_append() -> None:
    spec = PipelineSpec(
        job_name="ambiguous_filter_append",
        description="Filter records using complex logic and append partitioned.",
        sources=[DataEndpoint(name="raw_events", format="parquet", location="data/raw")],
        targets=[
            TargetEndpoint(
                name="out_events",
                input="filtered_events",
                format="parquet",
                location="data/out",
                write_mode="append",
                partition_by=["event_date"],
            )
        ],
        transformations=[
            TransformationStep(
                operation="filter",
                inputs=["raw_events"],
                output="filtered_events",
                expression=None,
            )
        ],
    )
    assert match_preset(spec, artifact_type="pyspark") is None


def test_unknown_preset_raises_value_error() -> None:
    spec = _csv_dedup_spec()
    with pytest.raises(ValueError, match="Unknown preset"):
        render_preset("nonexistent_preset", spec)


def test_rendered_code_remains_syntax_safe_with_quotes_in_spec_strings() -> None:
    spec = PipelineSpec(
        job_name="quoted_desc_job",
        description='Handle """triple quotes""" and \'single quotes\' safely.',
        sources=[
            DataEndpoint(
                name="raw_orders",
                format="csv",
                location=r"C:\data\raw\orders's.csv",
            )
        ],
        targets=[
            TargetEndpoint(
                name="curated_orders",
                input="raw_orders",
                format="parquet",
                location=r"C:\data\curated\orders",
            )
        ],
    )
    pyspark_match = render_if_matched(spec, artifact_type="pyspark")
    dag_match = render_if_matched(spec, artifact_type="airflow_dag")

    assert pyspark_match is not None
    assert dag_match is not None
    assert validate_code(pyspark_match.code).passed is True
    assert validate_code(dag_match.code).passed is True
