"""PySpark multi-source log processing and Catalyst skewed-join query plan analysis."""

from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path
from typing import Dict

from ..config import METRICS_DIR, REPORTS_DIR, SYNTHETIC_DATA_DIR

try:
    from pyspark.sql import SparkSession, functions as F

    PYSPARK_AVAILABLE = True
except ImportError:  # pragma: no cover - environment-dependent
    PYSPARK_AVAILABLE = False


def _ensure_java_home() -> None:
    """Set JAVA_HOME automatically if a standard Windows JDK installation exists."""
    if os.environ.get("JAVA_HOME"):
        return
    candidates = [
        Path(r"C:\Program Files\Java\jdk-26.0.1"),
        Path(r"C:\Program Files\Java\latest"),
        Path(r"C:\Program Files\Java\jre-1.8"),
    ]
    for path in candidates:
        if (path / "bin" / "java.exe").exists():
            os.environ["JAVA_HOME"] = str(path)
            os.environ["PATH"] = f"{path / 'bin'};{os.environ.get('PATH', '')}"
            break


def _capture_explain(df: object, mode: str = "formatted") -> str:
    """Capture Spark DataFrame.explain(mode=...) text output."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)  # type: ignore[attr-defined]
    return buf.getvalue().strip()


def run_pyspark_pipeline(data_dir: Path = SYNTHETIC_DATA_DIR) -> Dict[str, object]:
    """Ingest 5 log datasets via PySpark, analyze routes/customers, and compare Catalyst plans."""
    if not PYSPARK_AVAILABLE:
        return {
            "available": False,
            "reason": "pyspark is not installed in the active Python virtual environment.",
        }

    _ensure_java_home()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    spark = None
    try:
        spark = (
            SparkSession.builder.appName("RevenueManagementClickstream")
            .master("local[*]")
            .config("spark.driver.memory", "2g")
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        clickstream = spark.read.csv(str(data_dir / "clickstream_searches.csv"), header=True, inferSchema=True)
        flight_searches = spark.read.csv(str(data_dir / "flight_searches.csv"), header=True, inferSchema=True)
        hotel_searches = spark.read.csv(str(data_dir / "hotel_searches.csv"), header=True, inferSchema=True)
        bookings = spark.read.csv(str(data_dir / "booking_logs.csv"), header=True, inferSchema=True)
        cancellations = spark.read.csv(str(data_dir / "cancellation_logs.csv"), header=True, inferSchema=True)

        # Data cleaning & filtering
        clean_searches = (
            flight_searches.dropna(subset=["session_id", "customer_id", "route", "fare"])
            .filter((F.col("fare") > 0) & (F.col("days_left") >= 0))
            .dropDuplicates(["session_id"])
            .withColumn("search_ts", F.to_timestamp("search_timestamp"))
        )

        # Multi-table join: flight searches -> bookings -> cancellations
        funnel_df = (
            clean_searches.alias("s")
            .join(bookings.alias("b"), on="session_id", how="left")
            .join(cancellations.alias("c"), on="booking_id", how="left")
        )

        route_analysis = (
            funnel_df.groupBy(F.col("s.route").alias("route"))
            .agg(
                F.count("s.session_id").alias("total_searches"),
                F.count("b.booking_id").alias("total_bookings"),
                F.count("c.cancellation_id").alias("total_cancellations"),
                F.round(F.avg("s.fare"), 2).alias("avg_searched_fare"),
                F.round(F.avg("s.search_frequency"), 2).alias("avg_search_frequency"),
            )
            .withColumn(
                "conversion_rate_pct",
                F.round((F.col("total_bookings") / F.col("total_searches")) * 100.0, 2),
            )
            .orderBy(F.desc("total_searches"))
        )

        # Customer cross-sell search behaviour (combining flight + hotel intent)
        hotel_customer_summary = hotel_searches.groupBy("customer_id").agg(
            F.count("hotel_search_id").alias("hotel_searches_count"),
            F.round(F.avg("room_price"), 2).alias("avg_hotel_room_price"),
        )
        customer_behavior = (
            clean_searches.groupBy("customer_id")
            .agg(
                F.count("session_id").alias("flight_searches_count"),
                F.round(F.avg("fare"), 2).alias("avg_flight_fare_searched"),
                F.round(F.avg("search_frequency"), 2).alias("mean_search_freq"),
            )
            .join(hotel_customer_summary, on="customer_id", how="left")
            .fillna({"hotel_searches_count": 0, "avg_hotel_room_price": 0.0})
            .orderBy(F.desc("flight_searches_count"))
        )

        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        route_pd = route_analysis.toPandas()
        cust_pd = customer_behavior.limit(50).toPandas()
        route_pd.to_csv(METRICS_DIR / "unit5_spark_route_summary.csv", index=False)
        cust_pd.to_csv(METRICS_DIR / "unit5_spark_customer_behavior.csv", index=False)

        # --- Catalyst Optimization & Skewed Route-Key Join Analysis ---
        # Build route-level summary from bookings so join happens on the skewed 'route' key
        route_booking_agg = bookings.groupBy("route").agg(
            F.count("booking_id").alias("route_booking_cnt"),
            F.round(F.avg("fare"), 2).alias("route_avg_booked_fare"),
        )

        # 1) Baseline join: disable AQE and BroadcastHashJoin to inspect SortMergeJoin on skewed key
        spark.conf.set("spark.sql.adaptive.enabled", "false")
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        baseline_join = clickstream.join(route_booking_agg, on="route", how="inner")
        baseline_plan = _capture_explain(baseline_join, mode="formatted")
        baseline_count = baseline_join.count()

        # 2) Catalyst AQE + SkewJoin enabled with explicit repartitioning on route
        spark.conf.set("spark.sql.adaptive.enabled", "true")
        spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "10485760")
        aqe_join = clickstream.repartition(6, "route").join(route_booking_agg, on="route", how="inner")
        aqe_plan = _capture_explain(aqe_join, mode="formatted")
        aqe_count = aqe_join.count()

        # 3) Explicit Key Salting (salt buckets 0..3) to split hot DEL-BOM / NAG-BOM partitions
        n_salts = 4
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        left_salted = (
            clickstream.withColumn("salt", F.floor(F.rand(seed=42) * n_salts).cast("int"))
            .withColumn("salted_route", F.concat_ws("_", F.col("route"), F.col("salt")))
            .repartition(8, "salted_route")
        )
        right_replicated = (
            route_booking_agg.withColumn("salt", F.explode(F.array([F.lit(i) for i in range(n_salts)])))
            .withColumn("salted_route", F.concat_ws("_", F.col("route"), F.col("salt")))
            .repartition(8, "salted_route")
        )
        salted_join = left_salted.join(right_replicated, on="salted_route", how="inner")
        salted_plan = _capture_explain(salted_join, mode="formatted")
        salted_count = salted_join.count()

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        plan_report = REPORTS_DIR / "unit5_catalyst_plans.txt"
        plan_text = "\n\n".join(
            [
                "=== UNIT V: PYSPARK CATALYST QUERY PLAN COMPARISON ===",
                f"Row Counts -> Baseline: {baseline_count}, AQE: {aqe_count}, Salted: {salted_count}",
                "--- 1. BASELINE SKEWED ROUTE JOIN (AQE=false, Broadcast=-1 -> SortMergeJoin) ---\n" + baseline_plan,
                "--- 2. AQE + SKEW JOIN ENABLED (AQE=true, Broadcast=10MB -> AdaptiveSparkPlan / BroadcastHashJoin) ---\n"
                + aqe_plan,
                "--- 3. EXPLICIT KEY SALTING + REPARTITION (4 salt buckets on skewed route keys) ---\n"
                + salted_plan,
                "--- SUMMARY OF WHAT CHANGED ---\n"
                "1) Baseline forces SortMergeJoin with hash partitioning directly on 'route', concentrating DEL-BOM & NAG-BOM.\n"
                "2) Enabling Catalyst AQE and broadcast threshold allows Spark to switch the small route aggregate to BroadcastHashJoin, eliminating shuffle skew on the large clickstream side.\n"
                "3) When broadcast is disabled, explicit salting distributes hot route keys across 4 sub-partitions while preserving exact join row counts.",
            ]
        )
        plan_report.write_text(plan_text, encoding="utf-8")

        return {
            "available": True,
            "clickstream_rows": clickstream.count(),
            "flight_search_rows": clean_searches.count(),
            "hotel_search_rows": hotel_searches.count(),
            "booking_rows": bookings.count(),
            "cancellation_rows": cancellations.count(),
            "route_summary": route_pd,
            "catalyst_plan_report": str(plan_report),
            "join_counts_match": (baseline_count == aqe_count == salted_count),
        }
    except Exception as exc:  # pragma: no cover - Java/Spark runtime safety
        return {
            "available": False,
            "reason": f"PySpark execution failed ({type(exc).__name__}): {exc}",
        }
    finally:
        if spark is not None:
            spark.stop()
