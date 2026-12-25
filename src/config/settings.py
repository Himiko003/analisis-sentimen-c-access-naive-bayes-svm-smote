"""Centralized path and research configuration for the application.

All default model/vectorizer parameters that are not yet finalized in the
research proposal are explicitly documented as proposed defaults (usulan awal).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppPaths:
    """Resolved directory and artifact paths relative to project root."""

    root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    interim_dir: Path = PROJECT_ROOT / "data" / "interim"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    lexicon_dir: Path = PROJECT_ROOT / "data" / "lexicon"

    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    models_dir: Path = PROJECT_ROOT / "artifacts" / "models"
    metrics_dir: Path = PROJECT_ROOT / "artifacts" / "metrics"
    figures_dir: Path = PROJECT_ROOT / "artifacts" / "figures"
    configs_dir: Path = PROJECT_ROOT / "artifacts" / "configs"
    logs_dir: Path = PROJECT_ROOT / "artifacts" / "logs"

    raw_dataset_file: Path = PROJECT_ROOT / "data" / "raw" / "raw_dataset.csv"
    slang_dict_file: Path = PROJECT_ROOT / "data" / "lexicon" / "slang_dict.csv"
    positive_lexicon_file: Path = (
        PROJECT_ROOT / "data" / "lexicon" / "positive_lexicon.csv"
    )
    negative_lexicon_file: Path = (
        PROJECT_ROOT / "data" / "lexicon" / "negative_lexicon.csv"
    )
    lexicon_manifest_file: Path = (
        PROJECT_ROOT / "artifacts" / "configs" / "lexicon_manifest.json"
    )
    validated_dataset_file: Path = (
        PROJECT_ROOT / "data" / "interim" / "validated_dataset.csv"
    )
    dataset_audit_file: Path = (
        PROJECT_ROOT / "artifacts" / "metrics" / "dataset_audit.json"
    )
    initial_preprocessed_file: Path = (
        PROJECT_ROOT / "data" / "interim" / "initial_preprocessed_dataset.csv"
    )
    initial_preprocessing_report_file: Path = (
        PROJECT_ROOT / "artifacts" / "metrics" / "initial_preprocessing_report.json"
    )
    labeled_dataset_file: Path = (
        PROJECT_ROOT / "data" / "interim" / "labeled_dataset.csv"
    )
    labeling_report_file: Path = (
        PROJECT_ROOT / "artifacts" / "metrics" / "labeling_report.json"
    )
    final_preprocessed_file: Path = (
        PROJECT_ROOT / "data" / "processed" / "final_preprocessed_dataset.csv"
    )
    advanced_preprocessing_report_file: Path = (
        PROJECT_ROOT / "artifacts" / "metrics" / "advanced_preprocessing_report.json"
    )
    modeling_dataset_file: Path = (
        PROJECT_ROOT / "data" / "processed" / "modeling_dataset.csv"
    )
    modeling_data_audit_file: Path = (
        PROJECT_ROOT / "artifacts" / "metrics" / "modeling_data_audit.json"
    )
    train_dataset_file: Path = (
        PROJECT_ROOT / "data" / "processed" / "train_dataset.csv"
    )
    test_dataset_file: Path = (
        PROJECT_ROOT / "data" / "processed" / "test_dataset.csv"
    )
    split_manifest_file: Path = (
        PROJECT_ROOT / "artifacts" / "configs" / "split_manifest.json"
    )
    tfidf_vectorizer_file: Path = (
        PROJECT_ROOT / "artifacts" / "models" / "tfidf_vectorizer.joblib"
    )
    tfidf_metadata_file: Path = (
        PROJECT_ROOT / "artifacts" / "metrics" / "tfidf_metadata.json"
    )
    smote_report_file: Path = (
        PROJECT_ROOT / "artifacts" / "metrics" / "smote_report.json"
    )
    experiment_summary_file: Path = (
        PROJECT_ROOT / "artifacts" / "models" / "experiment_summary.json"
    )
    experiment_config_file: Path = (
        PROJECT_ROOT / "artifacts" / "configs" / "experiment_config.json"
    )
    experiment_runs_dir: Path = PROJECT_ROOT / "artifacts" / "runs"
    evaluation_results_file: Path = (
        PROJECT_ROOT / "artifacts" / "metrics" / "evaluation_comparison.json"
    )

    def ensure_directories(self) -> None:
        """Create required data and artifact directories if they do not exist."""
        directories = (
            self.raw_dir,
            self.interim_dir,
            self.processed_dir,
            self.lexicon_dir,
            self.models_dir,
            self.metrics_dir,
            self.figures_dir,
            self.configs_dir,
            self.logs_dir,
        )
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DataConfig:
    """Fixed research scope configuration for C-Access Play Store reviews."""

    app_name: str = "C-Access"
    play_store_package: str = "com.kci.access"
    period_start_year: int = 2023
    period_end_year: int = 2026
    expected_initial_count: int = 1888
    expected_period_count: int = 1888
    expected_raw_sha256: str = (
        "beff30fc1eccaf101e721039749b0da7ed11c9cc746cb797013af84581c012c8"
    )
    text_column: str = "content"
    score_column: str = "score"
    date_column: str = "date"
    min_score: int = 1
    max_score: int = 5
    duplicate_retention_policy: str = "keep_first_original_order"
    use_stemming: bool = True
    zero_polarity_label: str = "netral"
    exclude_zero_polarity_without_lexicon_match: bool = False
    test_size: float = 0.20
    train_size: float = 0.80
    stratify: bool = True


@dataclass(frozen=True)
class ProposedLabelingConfig:
    """Technical defaults for InSet Lexicon labeling and negation scope."""

    negation_words: Tuple[str, ...] = ("tidak", "bukan", "belum", "jangan")
    clause_boundary_words: Tuple[str, ...] = (
        "tapi",
        "tetapi",
        "namun",
        "melainkan",
        "sedangkan",
        "padahal",
    )
    negation_window: int = 2
    conflict_policy: str = "sum_weights"
    domain_stopwords: Tuple[str, ...] = (
        "aplikasi",
        "caccess",
        "access",
        "commuter",
        "kci",
    )


@dataclass(frozen=True)
class ProposedModelConfig:
    """Proposed baseline parameters (usulan awal, subject to final thesis review)."""

    random_state: int = 42
    tfidf_ngram_range: Tuple[int, int] = (1, 1)
    tfidf_max_features: int | None = None
    tfidf_min_df: int = 1
    tfidf_sublinear_tf: bool = False
    naive_bayes_alpha: float = 1.0
    svm_kernel: str = "linear"
    svm_c: float = 1.0
    smote_k_neighbors: int = 5
    smote_sampling_strategy: str = "auto"
    primary_metric: str = "macro_f1"


LABEL_ORDER: Tuple[str, ...] = ("Negatif", "Netral", "Positif")

SCENARIO_DEFINITIONS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("nb_no_smote", "Naive Bayes (Tanpa SMOTE)", "Naive Bayes", False),
    ("nb_smote", "Naive Bayes (Dengan SMOTE)", "Naive Bayes", True),
    ("svm_no_smote", "SVM (Tanpa SMOTE)", "SVM", False),
    ("svm_smote", "SVM (Dengan SMOTE)", "SVM", True),
)


@dataclass(frozen=True)
class ResearchConfig:
    """Top-level research configuration container."""

    title: str = (
        "Analisis Sentimen Ulasan Pengguna Aplikasi C-Access "
        "Menggunakan Algoritma Naive Bayes dan Support Vector Machine dengan SMOTE"
    )
    data: DataConfig = field(default_factory=DataConfig)
    labeling: ProposedLabelingConfig = field(default_factory=ProposedLabelingConfig)
    proposed: ProposedModelConfig = field(default_factory=ProposedModelConfig)
    scenarios: Tuple[str, ...] = (
        "Naive Bayes (Tanpa SMOTE)",
        "Naive Bayes (Dengan SMOTE)",
        "SVM (Tanpa SMOTE)",
        "SVM (Dengan SMOTE)",
    )


def get_app_paths() -> AppPaths:
    """Return default application paths and ensure base directories exist."""
    paths = AppPaths()
    paths.ensure_directories()
    return paths


def get_research_config() -> ResearchConfig:
    """Return the research methodology configuration."""
    return ResearchConfig()
