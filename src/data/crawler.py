"""Optional Google Play Store review crawler for C-Access (com.kci.access).

Crawling is strictly optional and never overwrites the established raw_dataset.csv.
Newly crawled reviews are exported to a separate timestamped CSV file.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from src.config.logging_config import get_logger
from src.config.settings import AppPaths, DataConfig, get_app_paths, get_research_config


logger = get_logger("data.crawler")


class CrawlError(Exception):
    """Raised when Google Play crawling fails due to network or API errors."""


@dataclass(frozen=True)
class CrawlResult:
    """Result summary of an optional Google Play Store crawling run."""

    df: pd.DataFrame
    output_path: Path
    package_id: str
    total_fetched: int
    in_period_count: int
    duplicate_count: int
    timestamp: str


def crawl_play_store_reviews(
    package_id: str | None = None,
    limit: int = 200,
    lang: str = "id",
    country: str = "id",
    period_start_year: int | None = None,
    period_end_year: int | None = None,
    output_dir: Path | None = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    scraper_fn: Optional[Callable[..., Any]] = None,
    paths: AppPaths | None = None,
    config: DataConfig | None = None,
) -> CrawlResult:
    """Fetch reviews from Google Play Store with pagination and export to timestamped CSV.

    Parameters
    ----------
    scraper_fn:
        Optional callable matching `google_play_scraper.reviews` signature for
        dependency injection in automated tests.
    """
    if limit <= 0:
        raise ValueError("Batas jumlah ulasan (limit) harus lebih dari 0.")

    app_paths = paths or get_app_paths()
    cfg = config or get_research_config().data
    pkg = package_id or cfg.play_store_package
    start_yr = period_start_year or cfg.period_start_year
    end_yr = period_end_year or cfg.period_end_year
    dest_dir = output_dir or app_paths.raw_dir
    dest_dir.mkdir(parents=True, exist_ok=True)

    if scraper_fn is None:
        try:
            from google_play_scraper import Sort, reviews as gps_reviews
            sort_newest = Sort.NEWEST
            scraper = gps_reviews
        except Exception as exc:
            raise CrawlError(f"Pustaka google-play-scraper tidak tersedia: {exc}") from exc
    else:
        sort_newest = "NEWEST"
        scraper = scraper_fn

    collected: List[Dict[str, Any]] = []
    continuation_token = None

    try:
        while len(collected) < limit:
            batch_size = min(100, limit - len(collected))
            batch, continuation_token = scraper(
                pkg,
                lang=lang,
                country=country,
                sort=sort_newest,
                count=batch_size,
                continuation_token=continuation_token,
            )
            if not batch:
                break
            collected.extend(batch)
            if progress_callback is not None:
                progress_callback(min(len(collected), limit), limit)
            if continuation_token is None:
                break
    except Exception as exc:
        logger.exception("Google Play crawling failed for %s: %s", pkg, exc)
        raise CrawlError(f"Gagal mengambil ulasan dari Google Play Store: {exc}") from exc

    records = [
        {
            cfg.text_column: item.get("content", ""),
            cfg.score_column: item.get("score"),
            cfg.date_column: item.get("at"),
        }
        for item in collected[:limit]
    ]
    df = pd.DataFrame(records, columns=[cfg.text_column, cfg.score_column, cfg.date_column])

    if not df.empty:
        dt = pd.to_datetime(df[cfg.date_column], errors="coerce")
        in_period = dt.notna() & (dt.dt.year >= start_yr) & (dt.dt.year <= end_yr)
        in_period_count = int(in_period.sum())
        duplicate_count = int(df[cfg.text_column].astype(str).duplicated(keep="first").sum())
    else:
        in_period_count = 0
        duplicate_count = 0

    ts_label = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = dest_dir / f"crawled_reviews_{ts_label}.csv"
    df.to_csv(output_path, index=False, encoding="utf-8")

    logger.info(
        "Crawled %d reviews for %s -> %s",
        len(df),
        pkg,
        output_path.name,
    )
    return CrawlResult(
        df=df,
        output_path=output_path,
        package_id=pkg,
        total_fetched=int(len(df)),
        in_period_count=in_period_count,
        duplicate_count=duplicate_count,
        timestamp=ts_label,
    )
