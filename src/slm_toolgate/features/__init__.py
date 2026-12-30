"""Feature extraction and verification for V3.

The extractor implements the frozen 18-feature Configuration C schema. It
never trains, fits, or changes any model/calibrator/threshold. Individual
feature verification statuses are reported explicitly rather than hidden.
"""
from .extractor import (
    FEATURE_EXTRACTION_STATUS,
    FeatureExtractionResult,
    FeatureExtractor,
    GenerationTrace,
    TokenStep,
    compute_arg_grounding_frac,
    compute_argument_count_ratio,
    compute_query_tool_cosine,
    compute_schema_complexity,
    extract_feature_vector,
    token_statistics_from_trace,
)
from .embeddings import EmbeddingBackend, MiniLMEmbedder, StaticEmbedder

__all__ = [
    "EmbeddingBackend",
    "FEATURE_EXTRACTION_STATUS",
    "FeatureExtractionResult",
    "FeatureExtractor",
    "GenerationTrace",
    "MiniLMEmbedder",
    "StaticEmbedder",
    "TokenStep",
    "compute_arg_grounding_frac",
    "compute_argument_count_ratio",
    "compute_query_tool_cosine",
    "compute_schema_complexity",
    "extract_feature_vector",
    "token_statistics_from_trace",
]
