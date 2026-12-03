from fractions import Fraction
import sys

import pyarrow as pa

from .corpus import CorpusConfig
from .text import clean_text, prefix_size, shingles
from .source import FIELDS, RAW_SCHEMA


def clean_and_find_pairs(records: list[dict], config: CorpusConfig, threshold: Fraction, master: str):
    from pyspark.sql import SparkSession, functions as F, types as T

    builder = (
        SparkSession.builder.master(master)
        .appName("ru-transformer-corpus")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.pyspark.python", sys.executable)
    )
    if master.startswith("local"):
        builder = builder.config("spark.driver.host", "127.0.0.1").config(
            "spark.driver.bindAddress", "127.0.0.1"
        )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        schema = T.StructType([T.StructField(name, T.StringType(), False) for name in FIELDS])
        min_chars = config.min_chars
        normalize = F.udf(lambda text: clean_text(text, min_chars), T.StringType())
        fingerprint = F.udf(shingles, T.ArrayType(T.LongType(), containsNull=False))
        prefix = F.udf(
            lambda keys: keys[:prefix_size(len(keys), threshold)],
            T.ArrayType(T.LongType(), containsNull=False),
        )

        cleaned = (
            spark.createDataFrame(pa.Table.from_pylist(records, schema=RAW_SCHEMA), schema)
            .withColumn("text", normalize(F.col("text")))
            .filter(F.col("text").isNotNull())
            .withColumn("digest", F.sha2("text", 256))
            .cache()
        )
        smallest = cleaned.groupBy("digest").agg(F.min("id").alias("representative"))
        with_representatives = cleaned.join(smallest, "digest")
        exact_edges = [
            (row.representative, row.id)
            for row in with_representatives.filter(F.col("id") != F.col("representative"))
            .select("representative", "id").collect()
        ]
        features = (
            with_representatives.filter(F.col("id") == F.col("representative"))
            .select("id", fingerprint("text").alias("keys"))
            .withColumn("size", F.size("keys").cast("long"))
            .cache()
        )
        exploded = features.select("id", "size", F.explode(prefix("keys")).alias("key"))
        left, right = exploded.alias("left"), exploded.alias("right")
        numerator, denominator = threshold.numerator, threshold.denominator
        candidates = (
            left.join(right, (F.col("left.key") == F.col("right.key")) & (F.col("left.id") < F.col("right.id")))
            .filter(
                F.least("left.size", "right.size") * denominator
                >= F.greatest("left.size", "right.size") * numerator
            )
            .select(F.col("left.id").alias("left_id"), F.col("right.id").alias("right_id"))
            .distinct()
        )
        verified = (
            candidates.join(
                features.select(F.col("id").alias("left_id"), F.col("keys").alias("left_keys")), "left_id"
            )
            .join(
                features.select(F.col("id").alias("right_id"), F.col("keys").alias("right_keys")), "right_id"
            )
            .filter(
                F.size(F.array_intersect("left_keys", "right_keys")).cast("long") * denominator
                >= F.size(F.array_union("left_keys", "right_keys")).cast("long") * numerator
            )
        )
        near_edges = [(row.left_id, row.right_id) for row in verified.select("left_id", "right_id").collect()]
        documents = [row.asDict() for row in cleaned.select(*FIELDS).toLocalIterator()]
        return documents, exact_edges, near_edges
    finally:
        spark.stop()
