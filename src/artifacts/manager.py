"""Artifact inspection, stale-state detection, and persistence manager."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config.logging_config import get_logger
from src.config.settings import AppPaths, SCENARIO_DEFINITIONS, get_app_paths, get_research_config
from src.data.loader import compute_file_sha256


logger = get_logger("artifacts.manager")


@dataclass(frozen=True)
class StageStatus:
    """Represents the readiness and freshness of a single research pipeline stage."""

    key: str
    title: str
    phase: str
    artifact_path: Path
    exists: bool
    description: str
    stale: bool = False

    @property
    def status_label(self) -> str:
        """Human-readable status label in Indonesian."""
        if not self.exists:
            return "Belum Tersedia"
        if self.stale:
            return "Kedaluwarsa (Stale)"
        return "Tersedia"


class ArtifactManager:
    """Centralized manager for checking, reading, and validating research artifacts."""

    def __init__(self, paths: AppPaths | None = None) -> None:
        self.paths = paths or get_app_paths()
        self.paths.ensure_directories()

    def read_json_artifact(self, path: Path) -> Optional[Dict[str, Any]]:
        """Safely read a JSON artifact if it exists and is valid JSON."""
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse JSON artifact %s: %s", path, exc)
            return None

    def get_dataset_audit(self) -> Optional[Dict[str, Any]]:
        """Return dataset_audit.json contents if available."""
        return self.read_json_artifact(self.paths.dataset_audit_file)

    def get_initial_preprocessing_report(self) -> Optional[Dict[str, Any]]:
        """Return initial_preprocessing_report.json contents if available."""
        return self.read_json_artifact(self.paths.initial_preprocessing_report_file)

    def get_lexicon_manifest(self) -> Optional[Dict[str, Any]]:
        """Return lexicon_manifest.json contents if available."""
        return self.read_json_artifact(self.paths.lexicon_manifest_file)

    def get_labeling_report(self) -> Optional[Dict[str, Any]]:
        """Return labeling_report.json contents if available."""
        return self.read_json_artifact(self.paths.labeling_report_file)

    def get_advanced_preprocessing_report(self) -> Optional[Dict[str, Any]]:
        """Return advanced_preprocessing_report.json contents if available."""
        return self.read_json_artifact(self.paths.advanced_preprocessing_report_file)

    def get_modeling_data_audit(self) -> Optional[Dict[str, Any]]:
        """Return modeling_data_audit.json contents if available."""
        return self.read_json_artifact(self.paths.modeling_data_audit_file)

    def get_split_manifest(self) -> Optional[Dict[str, Any]]:
        """Return split_manifest.json contents if available."""
        return self.read_json_artifact(self.paths.split_manifest_file)

    def get_tfidf_metadata(self) -> Optional[Dict[str, Any]]:
        """Return tfidf_metadata.json contents if available."""
        return self.read_json_artifact(self.paths.tfidf_metadata_file)

    def get_smote_report(self) -> Optional[Dict[str, Any]]:
        """Return smote_report.json contents if available."""
        return self.read_json_artifact(self.paths.smote_report_file)

    def get_experiment_summary(self) -> Optional[Dict[str, Any]]:
        """Return experiment_summary.json contents if available."""
        return self.read_json_artifact(self.paths.experiment_summary_file)

    def get_experiment_config(self) -> Optional[Dict[str, Any]]:
        """Return experiment_config.json contents if available."""
        return self.read_json_artifact(self.paths.experiment_config_file)

    def get_evaluation_comparison(self) -> Optional[Dict[str, Any]]:
        """Return evaluation_comparison.json contents if available."""
        return self.read_json_artifact(self.paths.evaluation_results_file)

    def get_scenario_classification_report(self, scenario_id: str) -> Optional[Dict[str, Any]]:
        """Return classification_report_<scenario_id>.json if available."""
        return self.read_json_artifact(
            self.paths.metrics_dir / f"classification_report_{scenario_id}.json"
        )

    def get_scenario_confusion_matrix(self, scenario_id: str) -> Optional[Dict[str, Any]]:
        """Return confusion_matrix_<scenario_id>.json if available."""
        return self.read_json_artifact(
            self.paths.metrics_dir / f"confusion_matrix_{scenario_id}.json"
        )

    def get_scenario_predictions(self, scenario_id: str) -> Optional[pd.DataFrame]:
        """Return predictions_<scenario_id>.csv DataFrame if available."""
        path = self.paths.metrics_dir / f"predictions_{scenario_id}.csv"
        if not path.is_file():
            return None
        try:
            return pd.read_csv(path, encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to read predictions %s: %s", path, exc)
            return None

    def list_experiment_runs(self) -> List[Dict[str, Any]]:
        """List historical experiment runs stored under artifacts/runs/."""
        if not self.paths.experiment_runs_dir.is_dir():
            return []
        runs: List[Dict[str, Any]] = []
        for subdir in sorted(self.paths.experiment_runs_dir.iterdir(), reverse=True):
            if subdir.is_dir():
                summary = self.read_json_artifact(subdir / "experiment_summary.json")
                if summary is not None:
                    runs.append(summary)
        return runs

    def is_validated_dataset_stale(self) -> bool:
        """Detect whether validated_dataset.csv is stale relative to its recorded raw source CSV."""
        if not self.paths.validated_dataset_file.is_file():
            return False
        audit = self.get_dataset_audit()
        if not audit:
            return True
        source_name = audit.get("source_file_name")
        source_path = (
            self.paths.raw_dir / source_name
            if source_name
            else self.paths.raw_dataset_file
        )
        if not source_path.is_file():
            return True
        current_source_sha = compute_file_sha256(source_path)
        return audit.get("source_checksum") != current_source_sha

    def is_initial_preprocessing_stale(self) -> bool:
        """Detect whether initial_preprocessed_dataset.csv is stale relative to upstream inputs."""
        if not self.paths.initial_preprocessed_file.is_file():
            return False
        report = self.get_initial_preprocessing_report()
        if not report or not self.paths.validated_dataset_file.is_file():
            return True
        current_val_sha = compute_file_sha256(self.paths.validated_dataset_file)
        if report.get("input_checksum") != current_val_sha:
            return True
        dict_info = report.get("normalization_dictionary", {})
        recorded_dict_sha = dict_info.get("sha256")
        if self.paths.slang_dict_file.is_file():
            current_dict_sha = compute_file_sha256(self.paths.slang_dict_file)
            if recorded_dict_sha != current_dict_sha:
                return True
        elif recorded_dict_sha is not None:
            return True
        return False

    def is_labeling_stale(self) -> bool:
        """Detect whether labeled_dataset.csv is stale relative to inputs, lexicons, or config."""
        if not self.paths.labeled_dataset_file.is_file():
            return False
        report = self.get_labeling_report()
        if (
            not report
            or not self.paths.initial_preprocessed_file.is_file()
            or not self.paths.positive_lexicon_file.is_file()
            or not self.paths.negative_lexicon_file.is_file()
        ):
            return True

        if report.get("input_checksum") != compute_file_sha256(
            self.paths.initial_preprocessed_file
        ):
            return True

        lex_src = report.get("lexicon_source", {})
        if lex_src.get("positive_sha256") != compute_file_sha256(
            self.paths.positive_lexicon_file
        ):
            return True
        if lex_src.get("negative_sha256") != compute_file_sha256(
            self.paths.negative_lexicon_file
        ):
            return True

        cfg = get_research_config().labeling
        rep_cfg = report.get("labeling_configuration", {})
        if rep_cfg.get("negation_window") != cfg.negation_window:
            return True
        if rep_cfg.get("conflict_policy") != cfg.conflict_policy:
            return True
        if rep_cfg.get("negation_words") != list(cfg.negation_words):
            return True
        return False

    def is_advanced_preprocessing_stale(self) -> bool:
        """Detect whether final_preprocessed_dataset.csv is stale relative to labeled input or config."""
        if not self.paths.final_preprocessed_file.is_file():
            return False
        report = self.get_advanced_preprocessing_report()
        if not report or not self.paths.labeled_dataset_file.is_file():
            return True
        if report.get("input_checksum") != compute_file_sha256(
            self.paths.labeled_dataset_file
        ):
            return True

        res_cfg = get_research_config()
        sw_cfg = report.get("stopword_configuration", {})
        st_cfg = report.get("stemming_configuration", {})
        if sw_cfg.get("domain_stopwords") != list(res_cfg.labeling.domain_stopwords):
            return True
        if sw_cfg.get("protected_negation_words") != list(res_cfg.labeling.negation_words):
            return True
        if st_cfg.get("enabled") != res_cfg.data.use_stemming:
            return True
        return False

    def has_complete_experiment_artifacts(self) -> bool:
        """Return True only when all required Phase 4 artifacts exist and run status is completed."""
        summary = self.get_experiment_summary()
        if not summary or summary.get("status") != "completed":
            return False

        required_files = [
            self.paths.modeling_dataset_file,
            self.paths.modeling_data_audit_file,
            self.paths.train_dataset_file,
            self.paths.test_dataset_file,
            self.paths.split_manifest_file,
            self.paths.tfidf_vectorizer_file,
            self.paths.tfidf_metadata_file,
            self.paths.smote_report_file,
            self.paths.experiment_config_file,
            self.paths.evaluation_results_file,
        ]
        for sid, _, _, _ in SCENARIO_DEFINITIONS:
            required_files.extend(
                [
                    self.paths.models_dir / f"{sid}.joblib",
                    self.paths.metrics_dir / f"predictions_{sid}.csv",
                    self.paths.metrics_dir / f"classification_report_{sid}.json",
                    self.paths.metrics_dir / f"confusion_matrix_{sid}.json",
                ]
            )
        return all(p.is_file() for p in required_files)

    def is_experiment_stale(self) -> bool:
        """Detect whether saved Phase 4 experiment results are stale relative to upstream data or config."""
        summary = self.get_experiment_summary()
        if summary is None:
            return False
        if not self.has_complete_experiment_artifacts():
            return True
        if not self.paths.final_preprocessed_file.is_file():
            return True

        current_final_sha = compute_file_sha256(self.paths.final_preprocessed_file)
        if summary.get("input_checksum") != current_final_sha:
            return True

        res_cfg = get_research_config()
        exp_cfg = self.get_experiment_config()
        if not exp_cfg:
            return True

        split_cfg = exp_cfg.get("split", {})
        if split_cfg.get("random_state") != res_cfg.proposed.random_state:
            return True
        if split_cfg.get("test_size") != res_cfg.data.test_size:
            return True
        if exp_cfg.get("tfidf", {}).get("ngram_range") != list(res_cfg.proposed.tfidf_ngram_range):
            return True
        if exp_cfg.get("smote", {}).get("k_neighbors") != res_cfg.proposed.smote_k_neighbors:
            return True

        model_checksums = summary.get("model_checksums", {})
        for sid, _, _, _ in SCENARIO_DEFINITIONS:
            m_path = self.paths.models_dir / f"{sid}.joblib"
            if model_checksums.get(sid) != compute_file_sha256(m_path):
                return True
        return False

    def get_pipeline_statuses(self) -> List[StageStatus]:
        """Inspect disk artifacts for each research stage without fabricating data."""
        raw_exists = self.paths.raw_dataset_file.is_file()
        val_exists = self.paths.validated_dataset_file.is_file()
        init_exists = self.paths.initial_preprocessed_file.is_file()
        lbl_exists = self.paths.labeled_dataset_file.is_file()
        adv_exists = self.paths.final_preprocessed_file.is_file()
        exp_exists = self.has_complete_experiment_artifacts()
        exp_stale = self.is_experiment_stale()

        cfg_data = get_research_config().data
        period_label = f"{cfg_data.period_start_year}–{cfg_data.period_end_year}"
        stages = [
            StageStatus(
                key="raw_dataset",
                title="Dataset Awal (Google Play)",
                phase="Phase 2",
                artifact_path=self.paths.raw_dataset_file,
                exists=raw_exists,
                description="Dataset ulasan C-Access (com.kci.access) sebelum validasi.",
            ),
            StageStatus(
                key="validated_dataset",
                title="Validasi Periode & Kualitas Data",
                phase="Phase 2",
                artifact_path=self.paths.validated_dataset_file,
                exists=val_exists,
                stale=self.is_validated_dataset_stale(),
                description=f"Seleksi periode {period_label} serta cek null dan duplikat content.",
            ),
            StageStatus(
                key="initial_preprocessing",
                title="Preprocessing Awal",
                phase="Phase 2",
                artifact_path=self.paths.initial_preprocessed_file,
                exists=init_exists,
                stale=self.is_initial_preprocessing_stale(),
                description="Cleaning, case folding, tokenizing, dan normalisasi kata tidak baku.",
            ),
            StageStatus(
                key="lexicon_labeling",
                title="Pelabelan Sentimen (InSet Lexicon)",
                phase="Phase 3",
                artifact_path=self.paths.labeled_dataset_file,
                exists=lbl_exists,
                stale=self.is_labeling_stale(),
                description="Skor polaritas InSet Lexicon + penanganan negasi (positif/negatif/netral).",
            ),
            StageStatus(
                key="advanced_preprocessing",
                title="Preprocessing Lanjutan",
                phase="Phase 3",
                artifact_path=self.paths.final_preprocessed_file,
                exists=adv_exists,
                stale=self.is_advanced_preprocessing_stale(),
                description="Stopword removal NLTK (pertahankan negasi) dan stemming Sastrawi.",
            ),
            StageStatus(
                key="training_experiment",
                title="TF-IDF, SMOTE & Training 4 Skenario",
                phase="Phase 4",
                artifact_path=self.paths.experiment_summary_file,
                exists=exp_exists,
                stale=exp_stale,
                description="Stratified split 80:20, TF-IDF train-only, SMOTE train-only, NB & SVM.",
            ),
            StageStatus(
                key="evaluation_comparison",
                title="Evaluasi & Perbandingan Model",
                phase="Phase 4",
                artifact_path=self.paths.evaluation_results_file,
                exists=exp_exists,
                stale=exp_stale,
                description="Accuracy, per-class & Macro/Weighted F1-score, dan Confusion Matrix.",
            ),
        ]
        return stages

    def get_summary_counts(self) -> Dict[str, int]:
        """Return counts of available vs pending research stage artifacts."""
        statuses = self.get_pipeline_statuses()
        available = sum(1 for s in statuses if s.exists)
        total = len(statuses)
        return {
            "available_stages": available,
            "pending_stages": total - available,
            "total_stages": total,
        }
